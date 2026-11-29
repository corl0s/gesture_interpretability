"""B3 cue conflict: separate the hand's direction from a drawn ray's direction.

The standard hand points at T.  A dashed line may agree with it or run toward F;
in the final condition the hand points at F while the line runs toward T.  Scores
are always oriented to the object indicated by the hand, so line-target choice is
reported separately.  Both name orders are summed for behaviour and tag readout.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from b3_ray_sweep import dashed  # noqa: E402
from b4_finetune import add_lora  # noqa: E402
from deixis import gesture as G  # noqa: E402
from deixis.common import base_parser, load_vlm, out_dir, save_json  # noqa: E402


CONDS = ("none", "agree", "line_to_foil", "foil_side_line_to_target", "foil_side_line_to_foil",
         "hand_to_foil_line_to_target")


def load_lora(vlm, path):
    state = torch.load(path, weights_only=False)
    mods = add_lora(vlm.model.model.language_model, state["rank"], state["alpha"], layers=state.get("layers"))
    assert len(mods) == len(state["A"]), (len(mods), len(state["A"]))
    for m, A, B in zip(mods, state["A"], state["B"]):
        m.A.data.copy_(A.to(m.A.device))
        m.B.data.copy_(B.to(m.B.device))
    return mods


def tip_from_pose(pose):
    base, aim = pose
    d = math.dist(base, aim)
    return (base[0] + (aim[0] - base[0]) * G.LEN / d, base[1] + (aim[1] - base[1]) * G.LEN / d)


def cue_clear(sc, pose, cue, obj_dir, hand_dir):
    """Reject alternate hand-to-foil poses whose cue crosses any object."""
    mask = G.cue_mask(cue, pose[0], pose[1], sc.hand, hand_dir)
    for name, cell in sc.objects:
        x0, y0, x1, y1 = G.obj_box(obj_dir, name, cell)
        if mask[max(0, y0 - G.MARGIN):min(G.CANVAS, y1 + G.MARGIN),
                max(0, x0 - G.MARGIN):min(G.CANVAS, x1 + G.MARGIN)].any():
            return False
    return True


def summary(rows, layers):
    out = {}
    for cond in CONDS:
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        ld = np.array([r["ld"] for r in sub])
        line = np.array([r["line_choice"] for r in sub if r["line_choice"] is not None])
        s = {"n": len(sub), "hand_target_acc": round(float((ld > 0).mean()), 4),
             "foil_choice_rate": round(float((ld < 0).mean()), 4), "median_ld": round(float(np.median(ld)), 4),
             "line_target_choice_rate": round(float(line.mean()), 4) if len(line) else None}
        for L in layers:
            tag = np.array([r[f"tag_L{L}"] for r in sub])
            s[f"tag_acc_L{L}"] = round(float((tag > 0).mean()), 4)
            s[f"tag_mean_L{L}"] = round(float(tag.mean()), 4)
        out[cond] = s
    return out


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=160)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--steer_dirs", required=True)
    p.add_argument("--layers", default="20,22,24")
    p.add_argument("--lora", default="")
    p.add_argument("--out_tag", default="")
    p.add_argument("--n_examples", type=int, default=1)
    p.add_argument("--save_every", type=int, default=10)
    args = p.parse_args()

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    mods = load_lora(vlm, args.lora) if args.lora else []
    od = out_dir(args, "gesture_conflict")
    ex_dir = os.path.join(od, "examples")
    os.makedirs(ex_dir, exist_ok=True)
    path = os.path.join(od, f"{args.cue}{'_ft' if args.lora else ''}{args.out_tag}.json")
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(x for x in args.exclude_hands.split(",") if x)]
    names = G.pool(args.kang_obj_dir)
    first = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first[a] != first[b] and last[a] != last[b]

    sd = torch.load(args.steer_dirs, weights_only=False)
    layers = [int(x) for x in args.layers.split(",") if x]
    W = {L: sd["dirs"][args.cue][sd["layers"].index(L)].float() for L in layers}
    rows = []
    example_counts = {}
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc=f"conflict {args.cue}")):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                rng.random()
                T, F = sc.objects[t][0], sc.objects[f][0]
                tc, fc = G.cell_center(sc.objects[t][1]), G.cell_center(sc.objects[f][1])
                far_pose = (G.cue_base(G.ORIGINS[origin], tc), tc)
                side_pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
                foil_pose = (G.cue_base(G.ORIGINS[origin], fc), fc)
                specs = []
                # (condition, image pose, hand target, line target or None)
                specs += [("none", far_pose, T, None), ("agree", far_pose, T, T),
                          ("line_to_foil", far_pose, T, F)]
                if side_pose is not None:
                    specs += [("foil_side_line_to_target", side_pose, T, T),
                              ("foil_side_line_to_foil", side_pose, T, F)]
                if cue_clear(sc, foil_pose, args.cue, args.kang_obj_dir, args.hand_dir):
                    specs.append(("hand_to_foil_line_to_target", foil_pose, F, T))
                for cond, pose, hand_target, line_target in specs:
                    img = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir, pose=pose)
                    if line_target is not None:
                        tip = tip_from_pose(pose)
                        endpoint = tc if line_target == T else fc
                        u = ((endpoint[0] - tip[0]) / math.dist(tip, endpoint),
                             (endpoint[1] - tip[1]) / math.dist(tip, endpoint))
                        img = dashed(img, tip, u, 1.5 * G.CANVAS)
                    if example_counts.get(cond, 0) < args.n_examples:
                        img.save(os.path.join(ex_dir, f"s{si}_{origin}_t{t}_f{f}_{cond}.jpg"), quality=85)
                        example_counts[cond] = example_counts.get(cond, 0) + 1
                    other = F if hand_target == T else T
                    ld, tag = 0.0, {L: 0.0 for L in layers}
                    for a, b in ((hand_target, other), (other, hand_target)):
                        enc = vlm.encode(img, G.QUERY.format(cue=G.CUE_WORD[args.cue], first=a, second=b),
                                         prefix=G.PREFIX.format(cue=G.CUE_WORD[args.cue]))
                        px = torch.tensor([vlm.find_token(enc, hand_target, 0), vlm.find_token(enc, other, 0)])
                        logits, acts = vlm.run_cache(enc, px, layers)
                        lp = torch.log_softmax(logits.float(), -1)
                        ld += float(lp[first[hand_target]] - lp[first[other]])
                        for i, L in enumerate(layers):
                            tag[L] += float((acts[i, 0] - acts[i, 1]) @ W[L])
                    line_choice = None if line_target is None else ((ld > 0) if line_target == hand_target else (ld < 0))
                    r = {"scene": si, "origin": origin, "hand": sc.hand, "target": T, "foil": F,
                         "condition": cond, "hand_target": hand_target, "line_target": line_target,
                         "ld": round(ld, 4), "hand_correct": ld > 0, "line_choice": line_choice}
                    r.update({f"tag_L{L}": round(v, 4) for L, v in tag.items()})
                    rows.append(r)
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    s = summary(rows, layers)
    save_json({"rows": rows, "summary": s, "cue": args.cue, "model": vlm.model_id, "layers": layers}, path)
    print(f"{args.cue}: n={len(rows)}")
    for k, v in s.items():
        print(f"  {k:32s} {v}")


if __name__ == "__main__":
    main()
