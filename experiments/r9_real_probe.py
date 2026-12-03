"""R9: fingertip-token probe on real photos (YouRefIt), the real-image analogue of b5_tip_probe and of Kang et al.'s
Fig. 8A failure diagnosis (correlational).

Frames and partners exactly as r8 (verified single pointing hand; partner b = another annotated object of the same
scene). One forward per frame (image tokens precede the text, so the question does not affect them; gesture A/B
question). Pre-hooks on every decoder layer record mean residuals of:
  TIP    image tokens in a disc around the detected fingertip (radius --tip_frac of the long side), minus tokens that
         overlap either object box (dilated by --obj_margin of the long side), so the tip is not the object itself;
  HAND   image tokens overlapping the hand's landmark box;
  TGT / OTH  image tokens in the target / other object's box; and the image mean.
Measures per layer:
  1. retrieval: is the TIP mean (minus image mean) more similar (cosine) to TGT or to OTH (each minus image mean)?
     Reported as "tip like the NEARER object", split by which object is nearer and by whether the model answered
     correctly (r8 gesture|base LD > 0, both orders summed; --r8 file).
  2. direction: ridge decoding (2-fold by scene) of the index-finger direction (cos, sin of MCP->TIP) from HAND and
     from TIP, against a position-only control (cubic in the fingertip x, y normalised by image size).
Outputs <out>/<model>/r9_real_probe/<split>{tag}.json.
"""
import json
import zlib
import math
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

from deixis.common import base_parser, load_vlm, out_dir, save_json
from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center, same_scene_pairs
from b3_region_patch import _disk_overlap, _positions_from_pred, _rect_overlap
from b5_tip_probe import ridge_cv
from r8_real_mech import QG, select_hands, strip


def main():
    p = base_parser(__doc__)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--split", default="test")
    p.add_argument("--tips", required=True)
    p.add_argument("--people", default="")
    p.add_argument("--r8", default="", help="r8 test.json, for model correctness per frame")
    p.add_argument("--max_side", type=int, default=1024)
    p.add_argument("--max_angle", type=float, default=20.0)
    p.add_argument("--min_ext", type=float, default=0.25)
    p.add_argument("--tip_frac", type=float, default=64 / 896)
    p.add_argument("--obj_margin", type=float, default=16 / 896)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--out_tag", default="")
    p.add_argument("--reft", default="", help="reft.pt: record the representations with the learned edit applied")
    args = p.parse_args()
    vlm = load_vlm(args)
    lm = vlm.model.model.language_model
    NL = vlm.n_layers
    st = {"groups": None, "img": None, "out": None}

    def make(L):
        def pre(module, a, kw):
            if st["groups"] is None:
                return None
            x = (a[0] if a else kw["hidden_states"])[0].float()
            st["out"]["_img"][L] = x[st["img"]].mean(0).cpu()
            for name, pos in st["groups"].items():
                if len(pos):
                    st["out"][name][L] = x[pos].mean(0).cpu()
            return None
        return pre
    for L in range(NL):
        lm.layers[L].register_forward_pre_hook(make(L), with_kwargs=True)

    bank = None
    if args.reft:
        from b4_reft import ReFTBank, reft_hooks
        saved = torch.load(args.reft, map_location="cpu", weights_only=False)
        bank = ReFTBank(saved["layers"], saved["pos"], saved["rank"], saved["d"], saved.get("share_pos", False))
        bank.load_state_dict({k: v for k, v in saved["state_dict"].items() if not k.endswith(".base")})
        bank.text_scope = saved.get("text_scope", "all")
        bank.to(vlm.device).eval()
        print(f"loaded ReFT {args.reft}")
    import contextlib

    def collect(enc, groups):
        st["groups"] = {k: v.to(vlm.device) for k, v in groups.items()}
        st["img"] = enc.image_pos.to(vlm.device)
        st["out"] = {k: [None] * NL for k in list(groups) + ["_img"]}
        try:
            with torch.no_grad(), (reft_hooks(vlm, bank, enc) if bank is not None else contextlib.nullcontext()):
                vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1)
        finally:
            out = st["out"]; st.update(groups=None, img=None, out=None)
        return {k: (torch.stack(v).numpy() if all(t is not None for t in v) else None) for k, v in out.items()}

    yr = YouRefIt(args.zip)
    refs_l = yr.refs(args.split); refs = {r.id: r for r in refs_l}
    people = json.load(open(args.people)) if args.people else {}
    hands, sel = select_hands(json.load(open(args.tips)), refs, people, args.max_angle, args.min_ext)
    print("hand selection:", sel)
    partner = {}
    for a, b in same_scene_pairs(refs_l):
        for x, y in ((a, b), (b, a)):
            if x.id in hands and x.id not in partner:
                partner[x.id] = y
    correct = {}
    if args.r8:
        for r in json.load(open(args.r8))["rows"]:
            correct[r["id"]] = r["res"]["gesture|base"] > 0
    ids = sorted(partner)
    if args.n:
        ids = random.Random(args.seed).sample(ids, min(args.n, len(ids)))
    recs = []
    for i in tqdm(ids, desc="r9"):
        a, b = refs[i], partner[i]
        na, nb = strip(a.target), strip(b.target)
        if not na or not nb or na.lower() == nb.lower():
            continue
        img, s = yr.image(a, args.max_side)
        lmk = hands[i]; tip = (lmk[8][0] * s, lmk[8][1] * s)
        R = args.tip_frac * max(img.size); mg = args.obj_margin * max(img.size)
        ta, tb = [v * s for v in a.bbox], [v * s for v in b.bbox]
        dil = lambda bx: (bx[0] - mg, bx[1] - mg, bx[2] + mg, bx[3] + mg)
        hx = [x * s for x, _ in lmk]; hy = [y * s for _, y in lmk]
        hand_box = (min(hx), min(hy), max(hx), max(hy))
        enc = vlm.encode(img, QG.format(A=na, B=nb))
        groups = {
            "TIP": _positions_from_pred(vlm, enc, lambda z: _disk_overlap(z, tip, R)
                                        and not _rect_overlap(z, dil(ta)) and not _rect_overlap(z, dil(tb))),
            "HAND": _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, hand_box)),
            "TGT": _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, ta)),
            "OTH": _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, tb)),
        }
        if not all(len(v) for v in groups.values()):
            continue
        cn = center(ta) if math.dist(tip, center(ta)) < math.dist(tip, center(tb)) else center(tb)
        mir = (2 * cn[0] - tip[0], 2 * cn[1] - tip[1])
        if R <= mir[0] <= img.width - R and R <= mir[1] <= img.height - R:
            mk = _positions_from_pred(vlm, enc, lambda z: _disk_overlap(z, mir, R)
                                      and not _rect_overlap(z, dil(ta)) and not _rect_overlap(z, dil(tb))
                                      and not _rect_overlap(z, hand_box))
            if len(mk):
                groups["MIR"] = mk
        f = collect(enc, groups)
        if any(v is None for v in f.values()):
            f = {k: v for k, v in f.items() if v is not None}
            if any(k not in f for k in ("TIP", "HAND", "TGT", "OTH", "_img")):
                continue
        d = (lmk[8][0] - lmk[5][0], lmk[8][1] - lmk[5][1]); n_ = math.hypot(*d) + 1e-9
        recs.append({"id": i, "scene": a.scene, "f": {k: v.astype(np.float16) for k, v in f.items()},
                     "target_nearer": math.dist(tip, center(ta)) < math.dist(tip, center(tb)),
                     "correct": correct.get(i), "dir": (d[0] / n_, d[1] / n_),
                     "tipn": (tip[0] / img.width, tip[1] / img.height), "n_tip": int(len(groups["TIP"]))})
    print(f"frames {len(recs)}")
    cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8))
    like_tgt = np.zeros((len(recs), NL), bool)
    for k, r in enumerate(recs):
        f = {kk: v.astype(np.float32) for kk, v in r["f"].items()}
        for L in range(NL):
            c = f["_img"][L]
            like_tgt[k, L] = cos(f["TIP"][L] - c, f["TGT"][L] - c) > cos(f["TIP"][L] - c, f["OTH"][L] - c)
    tn = np.array([r["target_nearer"] for r in recs])
    mi = [k for k, r in enumerate(recs) if "MIR" in r["f"]]
    if mi:  # mirrored disc: equally far from the nearer object, on its other side, away from the hand
        mir_near = np.zeros((len(mi), NL), bool)
        for j, k in enumerate(mi):
            f = {kk: v.astype(np.float32) for kk, v in recs[k]["f"].items()}
            for L in range(NL):
                c = f["_img"][L]
                lt = cos(f["MIR"][L] - c, f["TGT"][L] - c) > cos(f["MIR"][L] - c, f["OTH"][L] - c)
                mir_near[j, L] = lt if recs[k]["target_nearer"] else not lt
    like_near = np.where(tn[:, None], like_tgt, ~like_tgt)
    out = {"n": len(recs), "selection": sel, "layers": NL,
           "tip_like_nearer": like_near.mean(0).round(4).tolist(),
           "tip_like_target_when_target_nearer": like_tgt[tn].mean(0).round(4).tolist() if tn.any() else None,
           "tip_like_other_when_other_nearer": (~like_tgt[~tn]).mean(0).round(4).tolist() if (~tn).any() else None,
           "n_target_nearer": int(tn.sum()), "n_other_nearer": int((~tn).sum())}
    if mi:
        tip_near_same = np.where(tn[mi][:, None], like_tgt[mi], ~like_tgt[mi])
        out.update(n_mirror=len(mi), mirror_like_nearer=mir_near.mean(0).round(4).tolist(),
                   tip_like_nearer_mirror_frames=tip_near_same.mean(0).round(4).tolist())
    cor = np.array([r["correct"] if r["correct"] is not None else np.nan for r in recs], dtype=float)
    for name, mask in (("correct", cor == 1), ("wrong", cor == 0)):
        out[f"tip_like_target_{name}"] = like_tgt[mask].mean(0).round(4).tolist() if mask.any() else None
        out[f"n_{name}"] = int(mask.sum())
    m = (~tn) & (cor == 0)
    out["other_nearer_and_wrong_tip_like_other"] = (~like_tgt[m]).mean(0).round(4).tolist() if m.any() else None
    out["n_other_nearer_and_wrong"] = int(m.sum())
    groups_ = np.array([zlib.crc32(r["scene"].encode()) for r in recs])  # stable across runs
    Y = [r["dir"] for r in recs]
    def geo(t):
        x, y = t
        return [x, y, x * x, y * y, x * y, x ** 3, y ** 3, x * x * y, x * y * y]
    out["dir_r2_position_only"] = ridge_cv([geo(r["tipn"]) for r in recs], Y, groups_, (1e-4, 1e-3, 1e-2, 1e-1, 1, 10))
    for src in ("HAND", "TIP"):
        out[f"dir_r2_{src}"] = [ridge_cv([r["f"][src][L].astype(np.float32) - r["f"]["_img"][L].astype(np.float32)
                                          for r in recs], Y, groups_) for L in range(NL)]
    od = out_dir(args, "r9_real_probe")
    save_json(out, os.path.join(od, f"{args.split}{args.out_tag}.json"))
    print(f"n {out['n']}  target nearer {out['n_target_nearer']}  other nearer {out['n_other_nearer']}  "
          f"correct {out['n_correct']}  wrong {out['n_wrong']}  other-nearer&wrong {out['n_other_nearer_and_wrong']}")
    print("layer  tip~nearer  tip~tgt|tgt-nearer  tip~oth|oth-nearer  tip~tgt|correct  tip~tgt|wrong  dirR2 HAND / TIP")
    g = lambda k, L: (f"{out[k][L]:.3f}" if out.get(k) else "  -  ")
    for L in range(0, NL, 2):
        print(f"L{L:2d}   {out['tip_like_nearer'][L]:.3f}      {g('tip_like_target_when_target_nearer', L)}"
              f"              {g('tip_like_other_when_other_nearer', L)}              {g('tip_like_target_correct', L)}"
              f"          {g('tip_like_target_wrong', L)}       {out['dir_r2_HAND'][L]} / {out['dir_r2_TIP'][L]}")
    print(f"direction R2 from fingertip position alone: {out['dir_r2_position_only']}")
    if mi:
        print(f"distance control (n {len(mi)}): layer  tip~nearer  mirror-disc~nearer")
        for L in range(0, NL, 2):
            print(f"  L{L:2d}  {out['tip_like_nearer_mirror_frames'][L]:.3f}   {out['mirror_like_nearer'][L]:.3f}")


if __name__ == "__main__":
    main()
