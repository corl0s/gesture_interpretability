"""B3 foil sweep: vary proximity to the fingertip and angular distance from the pointing ray.

Gap rows use foil_side_pose at each requested fingertip-to-foil distance.  Angle rows retain the B1 far
hand pose and render the foil at the target's radial distance from the fingertip, rotated by each requested
angle.  Invalid/overlapping placements are skipped.  All scores and tag projections are summed over name orders.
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

from b4_finetune import add_lora  # noqa: E402
from deixis import gesture as G  # noqa: E402
from deixis.common import base_parser, load_vlm, out_dir, save_json  # noqa: E402


def load_lora(vlm, path):
    state = torch.load(path, weights_only=False)
    mods = add_lora(vlm.model.model.language_model, state["rank"], state["alpha"], layers=state.get("layers"))
    assert len(mods) == len(state["A"]), (len(mods), len(state["A"]))
    for m, A, B in zip(mods, state["A"], state["B"]):
        m.A.data.copy_(A.to(m.A.device))
        m.B.data.copy_(B.to(m.B.device))
    return mods


def clear_relocated(sc, t, f, center, pose, cue, obj_dir, hand_dir):
    """Placement must be on canvas, distinct from every object, and not crossed by the cue."""
    im = G.trimmed(obj_dir, sc.objects[f][0])
    x0, y0 = int(center[0] - im.width / 2), int(center[1] - im.height / 2)
    x1, y1 = x0 + im.width, y0 + im.height
    if x0 < G.MARGIN or y0 < G.MARGIN or x1 > G.CANVAS - G.MARGIN or y1 > G.CANVAS - G.MARGIN:
        return False
    for j, (name, cell) in enumerate(sc.objects):
        if j == f:
            continue
        a0, b0, a1, b1 = G.obj_box(obj_dir, name, cell)
        if not (x1 + G.MARGIN < a0 or a1 + G.MARGIN < x0 or y1 + G.MARGIN < b0 or b1 + G.MARGIN < y0):
            return False
    mask = G.cue_mask(cue, pose[0], pose[1], sc.hand, hand_dir)
    return not mask[max(0, y0 - G.MARGIN):min(G.CANVAS, y1 + G.MARGIN),
                    max(0, x0 - G.MARGIN):min(G.CANVAS, x1 + G.MARGIN)].any()


def summary(rows, layers):
    out = {}
    for kind in ("gap", "angle"):
        values = sorted({r[kind] for r in rows if r["sweep"] == kind})
        for value in values:
            sub = [r for r in rows if r["sweep"] == kind and r[kind] == value]
            ld = np.array([r["ld"] for r in sub])
            key = f"{kind}_{value:g}"
            s = {"n": len(sub), "hand_target_acc": round(float((ld > 0).mean()), 4),
                 "foil_choice_rate": round(float((ld < 0).mean()), 4), "median_ld": round(float(np.median(ld)), 4)}
            for L in layers:
                tag = np.array([r[f"tag_L{L}"] for r in sub])
                s[f"tag_acc_L{L}"] = round(float((tag > 0).mean()), 4)
                s[f"tag_mean_L{L}"] = round(float(tag.mean()), 4)
            out[key] = s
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
    p.add_argument("--gaps", default="40,70,110,170,240")
    p.add_argument("--angles", default="10,20,30,45,60")
    p.add_argument("--steer_dirs", required=True)
    p.add_argument("--layers", default="20,22,24")
    p.add_argument("--lora", default="")
    p.add_argument("--out_tag", default="")
    p.add_argument("--n_examples", type=int, default=1)
    p.add_argument("--save_every", type=int, default=10)
    args = p.parse_args()
    gaps = [float(x) for x in args.gaps.split(",") if x]
    angles = [float(x) for x in args.angles.split(",") if x]

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    mods = load_lora(vlm, args.lora) if args.lora else []
    od = out_dir(args, "gesture_foilsweep")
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
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc=f"foil sweep {args.cue}")):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                rng.random()
                T, F = sc.objects[t][0], sc.objects[f][0]
                tc = G.cell_center(sc.objects[t][1])
                geo = G.geometry(sc, origin, t)
                tip = geo["tip"]
                far_pose = (G.cue_base(G.ORIGINS[origin], tc), tc)
                specs = []  # sweep, value, pose, optional relocated foil centre
                for gap in gaps:
                    pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir, gap=gap)
                    if pose is not None:
                        specs.append(("gap", gap, pose, None))
                radius = math.dist(tip, tc)
                ux, uy = (tc[0] - tip[0]) / radius, (tc[1] - tip[1]) / radius
                for angle in angles:
                    # Alternate signs deterministically across scene/target so the angular data are balanced.
                    sign = 1 if (si + t) % 2 == 0 else -1
                    a = sign * math.radians(angle)
                    center = (tip[0] + radius * (ux * math.cos(a) - uy * math.sin(a)),
                              tip[1] + radius * (ux * math.sin(a) + uy * math.cos(a)))
                    if clear_relocated(sc, t, f, center, far_pose, args.cue, args.kang_obj_dir, args.hand_dir):
                        specs.append(("angle", angle, far_pose, center))
                for sweep, value, pose, center in specs:
                    img = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir, pose=pose,
                                   object_centers={f: center} if center is not None else None)
                    example_key = f"{sweep}{value:g}"
                    if example_counts.get(example_key, 0) < args.n_examples:
                        img.save(os.path.join(ex_dir, f"s{si}_{origin}_t{t}_f{f}_{sweep}{value:g}.jpg"), quality=85)
                        example_counts[example_key] = example_counts.get(example_key, 0) + 1
                    ld, tag = 0.0, {L: 0.0 for L in layers}
                    for a, b in ((T, F), (F, T)):
                        enc = vlm.encode(img, G.QUERY.format(cue=G.CUE_WORD[args.cue], first=a, second=b),
                                         prefix=G.PREFIX.format(cue=G.CUE_WORD[args.cue]))
                        px = torch.tensor([vlm.find_token(enc, T, 0), vlm.find_token(enc, F, 0)])
                        logits, acts = vlm.run_cache(enc, px, layers)
                        lp = torch.log_softmax(logits.float(), -1)
                        ld += float(lp[first[T]] - lp[first[F]])
                        for i, L in enumerate(layers):
                            tag[L] += float((acts[i, 0] - acts[i, 1]) @ W[L])
                    r = {"scene": si, "origin": origin, "hand": sc.hand, "target": T, "foil": F,
                         "sweep": sweep, "gap": value if sweep == "gap" else None,
                         "angle": value if sweep == "angle" else None, "ld": round(ld, 4),
                         "hand_correct": ld > 0, "foil_choice": ld < 0, "foil_center": center}
                    r.update({f"tag_L{L}": round(v, 4) for L, v in tag.items()})
                    rows.append(r)
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    s = summary(rows, layers)
    save_json({"rows": rows, "summary": s, "cue": args.cue, "model": vlm.model_id, "layers": layers,
               "gaps": gaps, "angles": angles}, path)
    print(f"{args.cue}: n={len(rows)}")
    for k, v in s.items():
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
