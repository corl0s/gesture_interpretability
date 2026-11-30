"""Region-wise residual patching for the foil-side fingertip-proximity effect.

For each foil-side image (CORRUPT) and its otherwise identical far image (CLEAN),
replace one CORRUPT resid_pre region with CLEAN activations, and also do the
reverse intervention.  Scores are summed over both orders of the two object
names, so LD is order-balanced: logP(target) - logP(foil).
"""
import json
import hashlib
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from b4_finetune import add_lora, parse_layers  # noqa: E402
from deixis import gesture as G  # noqa: E402
from deixis.common import base_parser, load_vlm, out_dir, save_json  # noqa: E402


REGIONS = ("FOIL", "TARGET", "TIP", "HAND", "RANDOM", "TEXT_PREFIX", "NAMES")


def _load_lora(vlm, path):
    state = torch.load(path, weights_only=False)
    mods = add_lora(vlm.model.model.language_model, state["rank"], state["alpha"],
                    layers=state.get("layers"))
    assert len(mods) == len(state["A"]), (len(mods), len(state["A"]))
    for mod, A, B in zip(mods, state["A"], state["B"]):
        mod.A.data.copy_(A.to(mod.A.device))
        mod.B.data.copy_(B.to(mod.B.device))
    return mods


def _rect_mask_overlap(mask, x0, y0, x1, y1):
    """Whether a floating pixel rectangle covers any True pixel in mask."""
    h, w = mask.shape
    xa, xb = max(0, int(math.floor(x0))), min(w, int(math.ceil(x1)))
    ya, yb = max(0, int(math.floor(y0))), min(h, int(math.ceil(y1)))
    return xa < xb and ya < yb and bool(mask[ya:yb, xa:xb].any())


def _rect_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _positions_from_pred(vlm, enc, pred):
    """Map a predicate on each merged-token pixel patch to sequence positions.

    image_grid_thw gives the pre-merge 16-pixel grid; VLM.encode turns it into
    enc.grid_hw by the spatial merge factor.  Thus each row-major merged token
    covers merged_px / enc.scale original-image pixels in each dimension.
    """
    rows, cols = enc.grid_hw
    sx, sy = enc.scale
    m = vlm.merged_px
    _, raw_h, raw_w = enc.inputs["image_grid_thw"][0].tolist()
    patch_px = int(vlm.model.config.vision_config.patch_size)
    merge = m // patch_px
    assert raw_h % merge == 0 and raw_w % merge == 0
    assert (rows, cols) == (raw_h // merge, raw_w // merge), (enc.grid_hw, (raw_h, raw_w), merge)
    assert rows * cols == len(enc.image_pos)
    # This is also a useful guard against accidental assumptions about 896px.
    assert abs(cols * m / sx - enc.image_size[0]) < 1e-5
    assert abs(rows * m / sy - enc.image_size[1]) < 1e-5
    picked = []
    for r in range(rows):
        for c in range(cols):
            patch = (c * m / sx, r * m / sy, (c + 1) * m / sx, (r + 1) * m / sy)
            if pred(patch):
                picked.append(r * cols + c)
    return enc.image_pos[picked].long()


def _disk_overlap(patch, xy, radius):
    x, y = xy
    px = min(max(x, patch[0]), patch[2])
    py = min(max(y, patch[1]), patch[3])
    return (px - x) ** 2 + (py - y) ** 2 <= radius ** 2


def _prefix_positions(vlm, enc, prefix):
    ids = vlm.tok.encode(prefix, add_special_tokens=False)
    got = enc.inputs["input_ids"][0, -len(ids):].tolist()
    assert got == ids, ("forced answer prefix does not occupy the input suffix", ids, got)
    return torch.arange(enc.seq_len - len(ids), enc.seq_len, dtype=torch.long)


def _ld(vlm, enc, target_id, foil_id, patch=None):
    logits = vlm.forward(enc, patch=patch)
    lp = torch.log_softmax(logits.float(), -1)
    return float(lp[target_id] - lp[foil_id])


def _summary(rows):
    ans = {}
    for direction in ("clean_to_corrupt", "corrupt_to_clean"):
        ans[direction] = {}
        for region in REGIONS:
            ans[direction][region] = {}
            for L in sorted({r["layer"] for r in rows}):
                sub = [r for r in rows if r["direction"] == direction and r["region"] == region and r["layer"] == L]
                if not sub:
                    continue
                frac = np.asarray([r["frac"] for r in sub if r["frac"] is not None], dtype=float)
                ld = np.asarray([r["ld_patched"] for r in sub], dtype=float)
                ans[direction][region][str(L)] = {
                    "n": len(sub), "n_nonzero_denom": len(frac),
                    "median_frac": round(float(np.median(frac)), 4) if len(frac) else None,
                    "iqr_frac": round(float(np.percentile(frac, 75) - np.percentile(frac, 25)), 4) if len(frac) else None,
                    "acc_patched": round(float((ld > 0).mean()), 4),
                }
    return ans


def _print_table(summary, layers):
    print("\nlayer x region: median frac [IQR], acc_patched")
    for direction, data in summary.items():
        print(" " + direction)
        print("  " + "region".ljust(14) + " ".join(f"L{L}".ljust(20) for L in layers))
        for region in REGIONS:
            vals = []
            for L in layers:
                s = data[region].get(str(L))
                vals.append("-" if not s or s["median_frac"] is None else
                            f"{s['median_frac']:.3f} [{s['iqr_frac']:.3f}] {s['acc_patched']:.3f}")
            print("  " + region.ljust(14) + " ".join(v.ljust(20) for v in vals))


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=140)
    p.add_argument("--layers", default="0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34")
    p.add_argument("--tip_radius", type=float, default=64.0)
    p.add_argument("--max_pairs", type=int, default=0, help="0 means no cap")
    p.add_argument("--all_pairs", action="store_true",
                   help="keep every pair (default: only clean LD > 0 and corrupt LD < 0)")
    p.add_argument("--lora", default="", help="optional b4_finetune lora.pt")
    p.add_argument("--out_tag", default="", help="suffix for <cue><out_tag>.json")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--save_every", type=int, default=5)
    args = p.parse_args()

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    layers = parse_layers(args.layers, vlm.n_layers)
    if any(L < 0 or L >= vlm.n_layers for L in layers):
        p.error(f"--layers must be decoder layers in [0, {vlm.n_layers - 1}]")
    if args.lora:
        mods = _load_lora(vlm, args.lora)
        print(f"loaded LoRA {args.lora}: {len(mods)} modules")
    od = out_dir(args, "gesture_regionpatch")
    path = os.path.join(od, f"{args.cue}{args.out_tag}.json")
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(x for x in args.exclude_hands.split(",") if x)]
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    rows, n_pairs = [], 0
    cw = G.CUE_WORD[args.cue]
    prefix = G.PREFIX.format(cue=cw)
    for si in tqdm(range(args.scene_start, args.scene_end), desc="region patch"):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                if args.max_pairs and n_pairs >= args.max_pairs:
                    break
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                rng.random()  # retain b3_reach's pair-stream convention
                pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
                if pose is None:
                    continue
                T, F = sc.objects[t][0], sc.objects[f][0]
                clean_img = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir)
                corrupt_img = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir, pose=pose)
                # cue_mask is the exact alpha layer composited by render, in canvas pixels.
                clean_base = G.cue_base(G.ORIGINS[origin], G.cell_center(sc.objects[t][1]))
                clean_hand = G.cue_mask(args.cue, clean_base, G.cell_center(sc.objects[t][1]), sc.hand, args.hand_dir)
                corrupt_hand = G.cue_mask(args.cue, pose[0], pose[1], sc.hand, args.hand_dir)
                either_hand = clean_hand | corrupt_hand
                ux = (pose[1][0] - pose[0][0]) / math.dist(pose[0], pose[1])
                uy = (pose[1][1] - pose[0][1]) / math.dist(pose[0], pose[1])
                foil_tip = (pose[0][0] + ux * G.LEN, pose[0][1] + uy * G.LEN)

                # Build once per name order: text positions vary with the wording, image positions do not.
                order_data = []
                for a, b in ((T, F), (F, T)):
                    question = G.QUERY.format(cue=cw, first=a, second=b)
                    clean = vlm.encode(clean_img, question, prefix=prefix)
                    corrupt = vlm.encode(corrupt_img, question, prefix=prefix)
                    assert clean.grid_hw == corrupt.grid_hw and torch.equal(clean.image_pos, corrupt.image_pos)
                    assert torch.equal(clean.inputs["input_ids"], corrupt.inputs["input_ids"])
                    foil_box = G.obj_box(args.kang_obj_dir, F, sc.objects[f][1])
                    target_box = G.obj_box(args.kang_obj_dir, T, sc.objects[t][1])
                    no_hand = lambda q: not _rect_mask_overlap(either_hand, *q)
                    regions = {
                        "FOIL": _positions_from_pred(vlm, corrupt, lambda q: _rect_overlap(q, foil_box) and no_hand(q)),
                        "TARGET": _positions_from_pred(vlm, corrupt, lambda q: _rect_overlap(q, target_box) and no_hand(q)),
                        "TIP": _positions_from_pred(vlm, corrupt, lambda q: _disk_overlap(q, foil_tip, args.tip_radius)),
                        "HAND": _positions_from_pred(vlm, corrupt, lambda q: _rect_mask_overlap(corrupt_hand, *q)),
                        "TEXT_PREFIX": _prefix_positions(vlm, corrupt, prefix),
                        "NAMES": torch.tensor([vlm.find_token(corrupt, T, 0), vlm.find_token(corrupt, F, 0)]),
                    }
                    # A background pool excludes every object, either hand, and the tip disk.
                    boxes = [G.obj_box(args.kang_obj_dir, n, c) for n, c in sc.objects]
                    bg = _positions_from_pred(vlm, corrupt, lambda q: no_hand(q) and not any(_rect_overlap(q, z) for z in boxes)
                                             and not _disk_overlap(q, foil_tip, args.tip_radius))
                    order_data.append((clean, corrupt, regions, bg))

                # Same deterministic background samples for clean->corrupt and reverse.
                pair_seed = f"{args.seed}-{si}-{origin}-{t}-{f}"
                base_clean = sum(_ld(vlm, x[0], first_tok[T], first_tok[F]) for x in order_data)
                base_corrupt = sum(_ld(vlm, x[1], first_tok[T], first_tok[F]) for x in order_data)
                if not args.all_pairs and not (base_clean > 0 > base_corrupt):
                    continue  # keep pairs where far is right and foil_side is wrong (the effect to localise)
                for region in REGIONS:
                    per_order_pos = []
                    for oi, (_, _, regions, bg) in enumerate(order_data):
                        pos = regions.get(region)
                        if region == "RANDOM":
                            # Match the object-sized FOIL intervention; it is the spatial control
                            # for the proposed object-local proximity feature.
                            want = len(regions["FOIL"])
                            seed_bytes = hashlib.sha256(f"{pair_seed}-{oi}-{region}".encode()).digest()
                            gen = torch.Generator().manual_seed(int.from_bytes(seed_bytes[:8], "little") % (2 ** 63 - 1))
                            pos = bg[torch.randperm(len(bg), generator=gen)[:min(want, len(bg))]] if len(bg) else bg
                        per_order_pos.append(pos)
                    # Source activations for every requested layer need only one forward pass
                    # per image/order/region; retaining them is modest because each is regional.
                    cached = []
                    for (clean, corrupt, _, _), pos in zip(order_data, per_order_pos):
                        if len(pos):
                            _, clean_act = vlm.run_cache(clean, pos, layers)
                            _, corrupt_act = vlm.run_cache(corrupt, pos, layers)
                        else:
                            clean_act = corrupt_act = None
                        cached.append((clean_act, corrupt_act))
                    for li, L in enumerate(layers):
                        patched_c, patched_f = 0.0, 0.0
                        for (clean, corrupt, _, _), pos, (clean_act, corrupt_act) in zip(order_data, per_order_pos, cached):
                            if len(pos):
                                pc = {L: (pos, clean_act[li])}
                                pf = {L: (pos, corrupt_act[li])}
                            else:
                                pc = pf = None
                            patched_c += _ld(vlm, corrupt, first_tok[T], first_tok[F], patch=pc)
                            patched_f += _ld(vlm, clean, first_tok[T], first_tok[F], patch=pf)
                        for direction, source, dest, patched in (
                            ("clean_to_corrupt", "clean", "corrupt", patched_c),
                            ("corrupt_to_clean", "corrupt", "clean", patched_f),
                        ):
                            source_ld = base_clean if source == "clean" else base_corrupt
                            dest_ld = base_corrupt if dest == "corrupt" else base_clean
                            denom = source_ld - dest_ld
                            rows.append({"scene": si, "origin": origin, "target": T, "foil": F, "hand": sc.hand,
                                         "direction": direction, "region": region, "layer": L,
                                         "n_pos": [len(x) for x in per_order_pos], "ld_clean": round(base_clean, 5),
                                         "ld_corrupt": round(base_corrupt, 5), "ld_patched": round(patched, 5),
                                         "frac": None if abs(denom) < 1e-8 else round((patched - dest_ld) / denom, 5)})
                n_pairs += 1
            if args.max_pairs and n_pairs >= args.max_pairs:
                break
        if args.save_every and (si - args.scene_start + 1) % args.save_every == 0:
            save_json({"rows": rows, "summary": _summary(rows)}, path)
        if args.max_pairs and n_pairs >= args.max_pairs:
            break
    summary = _summary(rows)
    save_json({"rows": rows, "summary": summary, "model": vlm.model_id, "cue": args.cue, "layers": layers,
               "tip_radius": args.tip_radius, "max_pairs": args.max_pairs, "mapping": {
                   "merged_px": vlm.merged_px, "description": "row-major image_grid_thw merged grid; each patch is mapped back through enc.scale"}}, path)
    print(f"saved {path}; pairs={n_pairs}")
    _print_table(summary, layers)


if __name__ == "__main__":
    main()
