"""R8: the synthetic pointing mechanism, tested on single real photos (YouRefIt), as Kang et al. tested spatial IDs:
components found on synthetic pairs are applied to real images and compared with matched random controls.
No real minimal pairs are needed.

Frames: YouRefIt test frames with a verified pointing hand (same rule as r7: index extended vs other fingers,
fingertip above hip height, MCP->TIP ray through the target box and within --max_angle of its centre, exactly one
such hand). Each frame x is paired with another annotated object b of the same scene (same_scene_pairs; the camera is
static within a scene, so b's box from its own frame is valid in x). Question (both option orders, summed):
  gesture : "Which object is the person pointing at?\nA) <a>\nB) <b>\nAnswer with A or B."
  language: "Which object is described by: \"<sentence>\"?\nA) ...\nB) ...\nAnswer with A or B."   (control)
LD = logP(correct letter) - logP(other), summed over both orders. Conditions per frame:
  A. head ablation at the text positions (question + answer): the 10 synthetic heads (--heads) vs the same number of
     random heads from the same layers (matched) vs random heads from any of L12-30. Zero-ablation of each head's
     slice at the o_proj input. Run for the gesture and the language prompt.
  B. attention knockout, text -> image tokens in a disc around the detected fingertip (radius --tip_frac of the long
     side, 64/896 as in the synthetic runs), layers --ko_layers; vs a disc of the same radius at a random spot that
     avoids the hand, the fingertip disc and both object boxes.
  C. attention of the tip-reading heads (--attn_heads) from the text positions to the fingertip disc vs the random disc.
  D. proximity (analysis only): base accuracy split by whether the target or the other object is nearer the fingertip.
Outputs <out>/<model>/r8_real_mech/<split>{tag}.json with rows and a printed summary.
"""
import json
import math
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

from deixis.common import base_parser, load_vlm, out_dir, save_json
from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center, mask_box, same_scene_pairs
from b3_region_patch import _disk_overlap, _positions_from_pred, _rect_overlap
from b5_knockout import install_knockout
from r6_fingertips import angle_to, ext_score, ray_hits_box

QG = "Which object is the person pointing at?\nA) {A}\nB) {B}\nAnswer with A or B."
QL = "Which object is described by: \"{S}\"?\nA) {A}\nB) {B}\nAnswer with A or B."
TOP10 = "22:10,19:21,18:15,22:11,23:26,17:4,21:18,23:30,21:11,25:12"


def select_hands(tips, refs, people, max_angle, min_ext):
    stats = {"frames": 0, "with_hand": 0, "chosen": 0, "ambiguous": 0}
    out = {}
    for i, v in tips.items():
        if i not in refs:
            continue
        stats["frames"] += 1
        if not v.get("n_hands"):
            continue
        stats["with_hand"] += 1
        r = refs[i]; tc = center(r.bbox)
        kp = (people.get(i) or {}).get("kpts")
        hip_y = min(kp[11][1], kp[12][1]) if kp and len(kp) > 12 else None
        c = []
        for k, h in enumerate(v["hands"]):
            lm = h["lm"]
            if ext_score(lm) < min_ext or (hip_y is not None and lm[8][1] > hip_y):
                continue
            if not ray_hits_box(lm[5], lm[8], r.bbox):
                continue
            ang = angle_to(lm[5], lm[8], tc)
            if ang <= max_angle:
                c.append((ang, k))
        if len(c) > 1:
            stats["ambiguous"] += 1
        elif c:
            out[i] = v["hands"][c[0][1]]["lm"]; stats["chosen"] += 1
    return out, stats


def hash_id(s):
    import zlib
    return zlib.crc32(s.encode()) % (2 ** 31)


def strip(t):
    import re
    return re.sub(r"(?i)^(a|an|the)\s+", "", t.strip()).strip()


def main():
    p = base_parser(__doc__)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--split", default="test")
    p.add_argument("--tips", required=True, help="fingertips_<split>.json from r6")
    p.add_argument("--people", default="")
    p.add_argument("--max_side", type=int, default=1024)
    p.add_argument("--max_angle", type=float, default=20.0)
    p.add_argument("--min_ext", type=float, default=0.25)
    p.add_argument("--heads", default=TOP10)
    p.add_argument("--attn_heads", default="18:15,22:11,23:30")
    p.add_argument("--rand_layers", default="12-30")
    p.add_argument("--ko_layers", default="12-23")
    p.add_argument("--tip_frac", type=float, default=64 / 896)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--out_tag", default="")
    p.add_argument("--extra", action="store_true",
                   help="add: the 3 tip-reading heads (+ matched random); fingertip knockout for the language prompt; "
                        "person-masked image; steering of the fingertip tokens toward the target")
    p.add_argument("--only_base", action="store_true", help="base condition only (e.g. with --reft)")
    p.add_argument("--reft", default="", help="reft.pt from b4_reft: apply the learned edit in every forward")
    p.add_argument("--steer_layers", default="20", help="decoder layers where the fingertip tokens are steered")
    p.add_argument("--steer_alpha", type=float, default=1.0)
    p.add_argument("--steer_sweep", default="", help="comma list of alphas: base + steer_tip / steer_tip_randdir per alpha "
                   "(at --steer_layers) only")
    p.add_argument("--head_scan", default="", help="JSON with summary.ranking (b5_head_patch output): ablate each of the "
                   "first --head_scan_n heads alone, gesture and language prompts; base + scan conditions only")
    p.add_argument("--head_scan_n", type=int, default=50)
    args = p.parse_args()
    random.seed(args.seed)
    vlm = load_vlm(args); vlm.answer_aliases = {}
    vlm.check_answer_vocab(["A", "B"])
    lm_ = vlm.model.model.language_model
    H = lm_.config.num_attention_heads
    dh = lm_.layers[0].self_attn.o_proj.in_features // H
    parse = lambda s: [(int(x.split(":")[0]), int(x.split(":")[1])) for x in s.split(",") if x.strip()]
    top = parse(args.heads)
    rl0, rl1 = (int(x) for x in args.rand_layers.split("-"))
    rng = random.Random(args.seed)
    matched = []
    for L, h in top:
        pool = [x for x in range(H) if (L, x) not in top and (L, x) not in matched]
        matched.append((L, rng.choice(pool)))
    anyrand = rng.sample([(L, h) for L in range(rl0, rl1 + 1) for h in range(H) if (L, h) not in top], len(top))
    sets = {"top": top, "matched": matched, "any": anyrand}
    if args.extra:  # the tip-reading heads alone, and the same number of random heads from their layers
        reader = parse(args.attn_heads)
        rmatched = []
        for L, h in reader:
            pool = [x for x in range(H) if (L, x) not in top and (L, x) not in reader and (L, x) not in rmatched]
            rmatched.append((L, rng.choice(pool)))
        sets.update(reader=reader, reader_matched=rmatched)
    scan = []
    if args.head_scan:
        scan = parse(",".join(json.load(open(args.head_scan))["summary"]["ranking"][:args.head_scan_n]))
        sets["scan"] = scan
        print(f"head scan: {len(scan)} heads")
    print("head sets:", {k: [f"{L}:{h}" for L, h in v] for k, v in sets.items()})

    cur = {"heads": {}, "pos": None}

    def pre(L):
        def f(module, a):
            hs = cur["heads"].get(L)
            if not hs:
                return None
            y = a[0].clone()
            for h in hs:
                y[0, cur["pos"], h * dh:(h + 1) * dh] = 0
            return (y,) + tuple(a[1:])
        return f
    for L in sorted({L for v in sets.values() for L, _ in v}):
        lm_.layers[L].self_attn.o_proj.register_forward_pre_hook(pre(L))
    steer_layers = [int(x) for x in args.steer_layers.split(",") if x.strip()]
    cur["steer"] = None

    def steer_pre(L):
        def f(module, a, kw):
            sp = cur["steer"]
            if sp is None:
                return None
            hs = a[0] if a else kw["hidden_states"]
            y = hs.clone()
            x = y[0]
            v = x[sp["tgt"]].float().mean(0) - x[sp["oth"]].float().mean(0)
            if sp["mode"] == "randdir":
                g = torch.Generator(device="cpu").manual_seed(sp["seed"] + L)
                r_ = torch.randn(v.shape, generator=g).to(v.device)
                v = r_ / r_.norm() * v.norm()
            x[sp["where"]] = (x[sp["where"]].float() + sp.get("alpha", args.steer_alpha) * v).to(x.dtype)
            if a:
                return (y,) + tuple(a[1:]), kw
            kw = dict(kw); kw["hidden_states"] = y
            return a, kw
        return f
    alphas = [float(x) for x in args.steer_sweep.split(",") if x.strip()]
    if args.extra or alphas:
        for L in steer_layers:
            lm_.layers[L].register_forward_pre_hook(steer_pre(L), with_kwargs=True)
    bank = None
    if args.reft:
        from b4_reft import ReFTBank, reft_hooks
        saved = torch.load(args.reft, map_location="cpu", weights_only=False)
        bank = ReFTBank(saved["layers"], saved["pos"], saved["rank"], saved["d"], saved.get("share_pos", False))
        bank.load_state_dict({k: v for k, v in saved["state_dict"].items() if not k.endswith(".base")})
        bank.text_scope = saved.get("text_scope", "all")
        bank.to(vlm.device).eval()
        print(f"loaded ReFT {args.reft}: layers {bank.layers}, pos {bank.pos}, rank {bank.rank}")
    import contextlib

    def edit(enc):
        return reft_hooks(vlm, bank, enc) if bank is not None else contextlib.nullcontext()
    st = install_knockout(vlm)
    k0, k1 = (int(x) for x in args.ko_layers.split("-"))
    ko_layers = set(range(k0, k1 + 1))

    def ld(enc, correct, heads=None, ko=None, steer=None):
        byL = {}
        for L, h in heads or []:
            byL.setdefault(L, []).append(h)
        cur.update(heads=byL, pos=vlm.text_positions(enc).to(vlm.device))
        if ko is not None:
            st.update(layers=ko_layers, q=vlm.text_positions(enc), k=ko)
        if steer is not None:
            cur["steer"] = {k: (v.to(vlm.device) if torch.is_tensor(v) else v) for k, v in steer.items()}
        try:
            with torch.no_grad(), edit(enc):
                lg = vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        finally:
            cur.update(heads={}, pos=None, steer=None); st.update(layers=set(), q=None, k=None)
        other = "B" if correct == "A" else "A"
        return vlm.answer_logprob(lg, correct) - vlm.answer_logprob(lg, other)

    def attn(enc, keysets):
        """Mean attention of each --attn_heads head from text positions to each key set (eager forward, once)."""
        cfg = lm_.config; old = cfg._attn_implementation
        cfg._attn_implementation = "eager"
        try:
            with torch.no_grad(), edit(enc):
                out = vlm.model(**enc.inputs, use_cache=False, output_attentions=True, logits_to_keep=1)
        finally:
            cfg._attn_implementation = old
        qpos = vlm.text_positions(enc).to(vlm.device)
        res = {}
        for L, h in parse(args.attn_heads):
            A = out.attentions[L][0, h].float()  # (q, k)
            for name, ks in keysets.items():
                res[f"{L}:{h}|{name}"] = float(A[qpos][:, ks.to(vlm.device)].sum(-1).mean()) if len(ks) else None
        return res

    yr = YouRefIt(args.zip)
    refs_l = yr.refs(args.split); refs = {r.id: r for r in refs_l}
    tips = json.load(open(args.tips))
    people = json.load(open(args.people)) if args.people else {}
    hands, sel = select_hands(tips, refs, people, args.max_angle, args.min_ext)
    print("hand selection:", sel)
    partner = {}
    for a, b in same_scene_pairs(refs_l):
        for x, y in ((a, b), (b, a)):
            if x.id in hands and x.id not in partner:
                partner[x.id] = y
    ids = sorted(partner)
    if args.n:
        ids = random.Random(args.seed).sample(ids, min(args.n, len(ids)))
    od = out_dir(args, "r8_real_mech"); path = os.path.join(od, f"{args.split}{args.out_tag}.json")
    rows = []
    for i in tqdm(ids, desc="r8"):
        a, b = refs[i], partner[i]
        img, s = yr.image(a, args.max_side)
        lmk = hands[i]; tip = (lmk[8][0] * s, lmk[8][1] * s)
        R = args.tip_frac * max(img.size)
        ta, tb = [v * s for v in a.bbox], [v * s for v in b.bbox]
        hx = [x * s for x, _ in lmk]; hy = [y * s for _, y in lmk]
        hand_box = (min(hx), min(hy), max(hx), max(hy))
        na, nb = strip(a.target), strip(b.target)
        if not na or not nb or na.lower() == nb.lower():
            continue
        rr = random.Random(f"{args.seed}-{i}")
        spot = None
        for _ in range(200):
            c = (rr.uniform(R, img.width - R), rr.uniform(R, img.height - R))
            disc = (c[0] - R, c[1] - R, c[0] + R, c[1] + R)
            if math.dist(c, tip) > 3 * R and not any(_rect_overlap(disc, bx) for bx in (ta, tb, hand_box)):
                spot = c; break
        row = {"id": i, "other_id": b.id, "target": na, "other": nb, "tip": tip,
               "tip_to_target": math.dist(tip, center(ta)), "tip_to_other": math.dist(tip, center(tb)),
               "has_rand_disc": spot is not None, "res": {}}
        pbox = (people.get(i) or {}).get("box")
        masked = mask_box(img, [v * s for v in pbox]) if (args.extra and pbox) else None
        for prompt in ("gesture", "language"):
            for order in (0, 1):
                A_, B_ = (na, nb) if order == 0 else (nb, na)
                corr = "A" if order == 0 else "B"
                q = QG.format(A=A_, B=B_) if prompt == "gesture" else QL.format(S=a.sentence, A=A_, B=B_)
                enc = vlm.encode(img, q)
                tipk = _positions_from_pred(vlm, enc, lambda z: _disk_overlap(z, tip, R))
                rk = _positions_from_pred(vlm, enc, lambda z: _disk_overlap(z, spot, R)) if spot else None
                if args.only_base:
                    conds = {"base": {}}
                elif alphas or scan:
                    conds = {"base": {}}
                    if alphas and prompt == "gesture":
                        tg = _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, ta))
                        ot = _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, tb))
                        if len(tg) and len(ot) and len(tipk):
                            for al in alphas:
                                sp = {"tgt": tg, "oth": ot, "seed": hash_id(i), "where": tipk, "alpha": al}
                                conds[f"steer_tip_a{al:g}"] = {"steer": dict(sp, mode="dir")}
                                conds[f"steer_tip_randdir_a{al:g}"] = {"steer": dict(sp, mode="randdir")}
                    for L, h in scan:
                        conds[f"head_{L}_{h}"] = {"heads": [(L, h)]}
                else:
                    conds = {"base": {}, "heads_top": {"heads": sets["top"]},
                             "heads_matched": {"heads": sets["matched"]}, "heads_any": {"heads": sets["any"]}}
                    if prompt == "gesture" or args.extra:
                        conds["ko_tip"] = {"ko": tipk}
                        if rk is not None:
                            conds["ko_rand"] = {"ko": rk}
                    if args.extra:
                        conds["heads_reader"] = {"heads": sets["reader"]}
                        conds["heads_reader_matched"] = {"heads": sets["reader_matched"]}
                        if prompt == "gesture":
                            tg = _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, ta))
                            ot = _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, tb))
                            if len(tg) and len(ot) and len(tipk):
                                base_sp = {"tgt": tg, "oth": ot, "seed": hash_id(i)}
                                conds["steer_tip"] = {"steer": dict(base_sp, where=tipk, mode="dir")}
                                conds["steer_tip_randdir"] = {"steer": dict(base_sp, where=tipk, mode="randdir")}
                                if rk is not None and len(rk):
                                    conds["steer_randdisc"] = {"steer": dict(base_sp, where=rk, mode="dir")}
                for cname, kw in conds.items():
                    key = f"{prompt}|{cname}"
                    row["res"][key] = row["res"].get(key, 0.0) + ld(enc, corr, **kw)
                if masked is not None and prompt == "gesture":
                    key = "gesture|person_masked"
                    row["res"][key] = row["res"].get(key, 0.0) + ld(vlm.encode(masked, q), corr)
                if prompt == "gesture" and order == 0 and not (args.only_base or alphas or scan):
                    row["n_tip_tokens"] = int(len(tipk))
                    ks = {"tip": tipk}
                    if rk is not None:
                        ks["rand"] = rk
                    row["attn"] = attn(enc, ks)
        rows.append(row)
        if len(rows) % 10 == 0:
            save_json({"rows": rows, "sets": {k: [f"{L}:{h}" for L, h in v] for k, v in sets.items()},
                       "selection": sel, "final": False}, path)
    keys = sorted({k for r in rows for k in r["res"]})
    summ = {"n": len(rows), "selection": sel}
    for k in keys:
        v = [r["res"][k] for r in rows if k in r["res"]]
        summ[k] = {"acc": round(float(np.mean([x > 0 for x in v])), 4), "ld_median": round(float(np.median(v)), 3),
                   "n": len(v)}
    for k in keys:  # drop in LD relative to base, paired per frame
        if k.endswith("|base"):
            continue
        pr, _ = k.split("|")
        d = [r["res"][k] - r["res"][f"{pr}|base"] for r in rows if k in r["res"]]
        summ[k]["delta_ld_median"] = round(float(np.median(d)), 3)
    for k in keys:  # flips of base-correct frames, and gains on base-wrong frames
        if k.endswith("|base"):
            continue
        pr = k.split("|")[0]
        ok = [r for r in rows if k in r["res"] and r["res"][f"{pr}|base"] > 0]
        bad = [r for r in rows if k in r["res"] and r["res"][f"{pr}|base"] <= 0]
        summ[k]["flip_correct_to_wrong"] = round(float(np.mean([r["res"][k] <= 0 for r in ok])), 4) if ok else None
        summ[k]["fix_wrong_to_right"] = round(float(np.mean([r["res"][k] > 0 for r in bad])), 4) if bad else None
    near = [r for r in rows if r["tip_to_target"] < r["tip_to_other"]]
    far = [r for r in rows if r["tip_to_target"] >= r["tip_to_other"]]
    for k in keys:
        if k.startswith("gesture|"):
            summ.setdefault("other_nearer_acc", {})[k] = round(float(np.mean([r["res"][k] > 0 for r in far if k in r["res"]])), 4) if far else None
    summ["proximity"] = {"target_nearer_acc": round(float(np.mean([r["res"]["gesture|base"] > 0 for r in near])), 4) if near else None,
                         "other_nearer_acc": round(float(np.mean([r["res"]["gesture|base"] > 0 for r in far])), 4) if far else None,
                         "n_target_nearer": len(near), "n_other_nearer": len(far)}
    att = {}
    for r in rows:
        for k, v in (r.get("attn") or {}).items():
            if v is not None:
                att.setdefault(k, []).append(v)
    summ["attention_median"] = {k: round(float(np.median(v)), 4) for k, v in sorted(att.items())}
    save_json({"rows": rows, "summary": summ, "sets": {k: [f"{L}:{h}" for L, h in v] for k, v in sets.items()},
               "final": True, "args": vars(args)}, path)
    print(json.dumps(summ, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
