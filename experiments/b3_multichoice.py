"""B3 multichoice: test pointing beyond two answer choices.

Each valid B3 reach item is rendered at far/near/touch and, where possible, at a
foil-side pose (110 px) and a wider foil-side pose (170 px).  ``nway`` scores all
object names by their complete teacher-forced continuation, with two shuffled
option orders; ``free`` greedily names an object without being shown options.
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


CONDS = ("far", "near", "touch", "foil_side", "foil_side_wide")


def load_lora(vlm, path):
    ls = torch.load(path, weights_only=False)
    mods = add_lora(vlm.model.model.language_model, ls["rank"], ls["alpha"], layers=ls.get("layers"))
    assert len(mods) == len(ls["A"]), (len(mods), len(ls["A"]))
    for m, A, B in zip(mods, ls["A"], ls["B"]):
        m.A.data.copy_(A.to(m.A.device))
        m.B.data.copy_(B.to(m.B.device))
    print(f"loaded LoRA {path}: {len(mods)} modules")


def answer_token_ids(vlm, name):
    """IDs for the full continuation after the trailing ``the`` in G.PREFIX."""
    return vlm.tok.encode(" " + name, add_special_tokens=False)


def full_name_logprob(vlm, image, question, prefix, name):
    """Teacher-force every subtoken of ``name`` rather than only its first token."""
    ids = answer_token_ids(vlm, name)
    enc = vlm.encode(image, question, prefix=prefix + " " + name)
    # The final len(ids) input tokens are the answer; logits immediately before
    # them predict their respective tokens.  Ask the model for all positions.
    out = vlm.model(**enc.inputs, use_cache=False)
    logits = out.logits[0].float()
    lp = torch.log_softmax(logits[-len(ids) - 1:-1], -1)
    pos = torch.arange(len(ids), device=lp.device)
    return float(lp[pos, torch.tensor(ids, device=lp.device)].sum().cpu())


def pose_geometry(sc, origin, t, cond, pose=None):
    """Nearest objects/ray and target proximity rank for the rendered cue."""
    tc = G.cell_center(sc.objects[t][1])
    if pose is None:
        geo = G.geometry(sc, origin, t, reach=cond if cond in ("near", "touch") else None)
        tip = geo["tip"]
        base, aim = G.cue_base(G.ORIGINS[origin], tc, cond if cond in ("near", "touch") else None), tc
    else:
        base, aim = pose
        ux, uy = (aim[0] - base[0], aim[1] - base[1])
        norm = math.hypot(ux, uy)
        tip = (base[0] + G.LEN * ux / norm, base[1] + G.LEN * uy / norm)
    centres = [G.cell_center(cell) for _, cell in sc.objects]
    distances = [math.dist(tip, c) for c in centres]
    tip_i = int(np.argmin(distances))
    ray = (aim[0] - tip[0], aim[1] - tip[1])
    ray_norm = math.hypot(*ray)
    angles = []
    for c in centres:
        v = (c[0] - tip[0], c[1] - tip[1])
        v_norm = math.hypot(*v)
        cosine = max(-1.0, min(1.0, (ray[0] * v[0] + ray[1] * v[1]) / (ray_norm * v_norm)))
        angles.append(math.degrees(math.acos(cosine)))
    ray_i = int(np.argmin(angles))
    rank = 1 + sum(d < distances[t] for d in distances)
    return {"tip_nearest": sc.objects[tip_i][0], "ray_nearest": sc.objects[ray_i][0],
            "target_tip_rank": rank, "tip_distance": round(distances[t], 3)}


def parse_generation(text, names):
    clean = text.strip()
    if not clean:
        return "unparsed"
    lower = clean.casefold()
    hits = [n for n in names if n.casefold() in lower]
    return max(hits, key=len) if hits else "other"


def summarize(rows):
    summary = {}
    for fmt in sorted({r["format"] for r in rows}):
        summary[fmt] = {}
        for cond in CONDS:
            sub = [r for r in rows if r["format"] == fmt and r["cond"] == cond]
            if not sub:
                continue
            def rate(pred):
                return round(float(np.mean(pred)), 4)
            hard = [r for r in sub if not r["tip_nearest_is_target"]]
            easy = [r for r in sub if r["tip_nearest_is_target"]]
            s = {"n": len(sub),
                 "target_rate": rate([r["prediction"] == r["target"] for r in sub]),
                 "tipnearest_rate": rate([r["prediction"] == r["tip_nearest"] for r in sub]),
                 "other_rate": rate([r["prediction"] == "other" if fmt == "free"
                                      else r["prediction"] not in (r["target"], r["tip_nearest"])
                                      for r in sub]),
                 "tipnearest_is_target": {"n": len(easy), "target_rate": rate([r["prediction"] == r["target"] for r in easy]) if easy else None},
                 "tipnearest_not_target": {"n": len(hard), "target_rate": rate([r["prediction"] == r["target"] for r in hard]) if hard else None}}
            if fmt == "nway":
                s["mean_target_rank"] = round(float(np.mean([r["target_score_rank"] for r in sub])), 4)
            else:
                s["unparsed_rate"] = rate([r["prediction"] == "unparsed" for r in sub])
                s["examples"] = [{"target": r["target"], "prediction": r["prediction"], "generation": r["generation"]}
                                 for r in sub[:20]]
            summary[fmt][cond] = s
    return summary


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--formats", default="nway,free", help="comma-separated: nway,free")
    p.add_argument("--conds", default=",".join(CONDS), help="comma-separated conditions")
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=160)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--lora", default="", help="lora.pt from b4_finetune")
    p.add_argument("--out_tag", default="", help="suffix for the output file name")
    args = p.parse_args()
    formats = tuple(x for x in args.formats.split(",") if x)
    conds = tuple(x for x in args.conds.split(",") if x)
    bad = set(formats) - {"nway", "free"}
    if bad or set(conds) - set(CONDS):
        p.error(f"unknown formats/conditions: {bad or (set(conds) - set(CONDS))}")

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    if args.lora:
        load_lora(vlm, args.lora)
    od = out_dir(args, "gesture_multichoice")
    path = os.path.join(od, f"{args.cue}{args.out_tag}.json")
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(filter(None, args.exclude_hands.split(",")))]
    names = G.pool(args.kang_obj_dir)
    first = {n: answer_token_ids(vlm, n)[0] for n in names}
    last = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first[a] != first[b] and last[a] != last[b]

    cw = G.CUE_WORD[args.cue]
    rows = []
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc=f"multichoice {args.cue}")):
        far = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        allr = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed,
                            reaches=("far", "near", "touch"))
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in far.valid.items():
            for t in targets:
                f = G.foil_index(far, t, origin, rng, ok_pair)
                rng.random()  # retain b3_reach's draw sequence
                side = G.foil_side_pose(far, t, f, args.kang_obj_dir, args.hand_dir)
                wide = G.foil_side_pose(far, t, f, args.kang_obj_dir, args.hand_dir, gap=170)
                available = {"far": None}
                if t in allr.valid.get(origin, []):
                    available.update({"near": None, "touch": None})
                if side is not None:
                    available["foil_side"] = side
                if wide is not None:
                    available["foil_side_wide"] = wide
                scene_names = [n for n, _ in far.objects]
                for cond in conds:
                    if cond not in available:
                        continue
                    pose = available[cond]
                    image = G.render(far, origin, t, args.cue, args.kang_obj_dir, args.hand_dir,
                                     reach=cond if cond in ("near", "touch") else None, pose=pose)
                    geo = pose_geometry(far, origin, t, cond, pose)
                    common = {"scene": si, "origin": origin, "hand": far.hand, "cond": cond,
                              "target": far.objects[t][0], "foil": far.objects[f][0], "objects": scene_names,
                              **geo, "tip_nearest_is_target": geo["tip_nearest"] == far.objects[t][0]}
                    if "nway" in formats:
                        orders, score_sets = [], []
                        for order_i in range(2):
                            order = scene_names[:]
                            random.Random(f"{args.seed}-nway-{si}-{origin}-{t}-{cond}-{order_i}").shuffle(order)
                            question = (f"Which object is the {cw} pointing at? Options: "
                                        + ", ".join(order) + ". Answer with the object name.")
                            prefix = G.PREFIX.format(cue=cw)
                            scores = {name: full_name_logprob(vlm, image, question, prefix, name) for name in order}
                            orders.append(order)
                            score_sets.append(scores)
                        mean_scores = {n: sum(s[n] for s in score_sets) / 2 for n in scene_names}
                        ranked = sorted(scene_names, key=lambda n: mean_scores[n], reverse=True)
                        rows.append({**common, "format": "nway", "orders": orders,
                                     "scores": {n: round(mean_scores[n], 4) for n in scene_names},
                                     "prediction": ranked[0], "target_score_rank": ranked.index(common["target"]) + 1})
                    if "free" in formats:
                        question = f"What is the {cw} pointing at? Answer with the object name only."
                        generation = vlm.generate(vlm.encode(image, question), max_new_tokens=8)
                        rows.append({**common, "format": "free", "generation": generation,
                                     "prediction": parse_generation(generation, scene_names)})
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    summary = summarize(rows)
    save_json({"rows": rows, "summary": summary, "cue": args.cue, "model": vlm.model_id,
               "formats": formats, "conds": conds, "k": args.k}, path)
    print("format cond                 n  target  tipnear  other  target|tip!=target  rank  unparsed")
    for fmt, by_cond in summary.items():
        for cond, metrics in by_cond.items():
            hard = metrics["tipnearest_not_target"]
            hard_rate = "-" if hard["target_rate"] is None else f"{hard['target_rate']:.4f}"
            rank = metrics.get("mean_target_rank")
            unparsed = metrics.get("unparsed_rate")
            print(f"{fmt:6s} {cond:20s} {metrics['n']:3d}  {metrics['target_rate']:.4f}  "
                  f"{metrics['tipnearest_rate']:.4f}  {metrics['other_rate']:.4f}  {hard_rate:>18s}  "
                  f"{'-' if rank is None else f'{rank:.3f}':>4s}  {'-' if unparsed is None else f'{unparsed:.4f}':>8s}")


if __name__ == "__main__":
    main()
