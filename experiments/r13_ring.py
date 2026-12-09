"""R13: systematic ring study (Harry, 2026-12-03; plan in notes/ring_study_prereg_2026-12-09.md).

An arrow and N objects (Kang renders) evenly spaced on a circle, black 896 x 896 canvas. Every base scene
(12 objects drawn from the pool, a target slot, a side) is rendered in every condition below, so conditions
are compared within scene (paired design).

  E1 arrow position : centre | on the line (gap .2R) | tip beside the neighbour | tip beside a far object
  E2 tip distance   : on the line, gap from the target's edge .6R | .4R | .2R | 0 (touching)
  E3 circle size    : centre arrow, radius small | medium | big
  E4 objects        : centre arrow, N = 8 | 10 | 12
  E5 arrow length   : centre arrow, short | medium | long
  E6 position x size: E1 positions x {small, big} (medium is E1)
  E0 controls       : no arrow | arrow aimed at the gap between the target and its neighbour
Default: N = 8, medium radius, medium arrow. Identical conditions are rendered once (21 images per base scene).

Each image is asked in three formats, all as lettered options scored at the answer position (one forward pass
per prompt; log-probabilities of every option letter are saved):
  2way : target + competitor (the object beside the tip, else the neighbour on the scene's side), both orders
  3way : target + both neighbours, 3 cyclic rotations
  nway : all N objects, a shuffled list in 3 rotations (offsets 0, N/3, 2N/3)
Per row we save, for every listed object, its angle from the arrow direction, its distance from the tip and its
list position (inputs to the conditional-logit choice model in r13_ring_analyse.py).

--render_only writes example images (CPU; no model). Rows are appended to a JSONL file and resumed by key.
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw

from deixis import gesture as G  # noqa: E402
from deixis.stimuli import draw_arrow  # noqa: E402

S = 896
C = (S / 2, S / 2)
OBJ = 110                                   # longest side of each object (px)
RADII = {"S": 210, "M": 280, "L": 340}
LENGTHS = {"short": 110, "med": 170, "long": 240}
ARROW_K = 1.6                               # head 42 px, shaft 14 px
ARROW_COLOR = G.ARROW_COLOR
DIST_GAPS = {"d60": 0.6, "d40": 0.4, "d20": 0.2, "d0": 0.0}   # tip -> target edge, fraction of the radius
BESIDE_GAP = 50                             # tip -> foil edge (px); gen 1-2: 25
BESIDE_CLEAR = 30                           # beside: tip -> target line clearance from other objects (px)
NEAREST_MARGIN = 1.25                       # beside: every other object >= this x farther from the tip than the foil
BESIDE_RATIO = 1.5                          # tip -> target must be >= this x tip -> foil (gen 1 used 2.0)
MARGIN = 6
LETTERS = "ABCDEFGHIJKL"
GEN = 3   # generator version: 2 = clear tip -> target line; 3 = beside tip farther from the foil (50 px), line
          # >= 30 px clear of other objects, foil clearly nearest (next object >= 1.25 x farther)
QUESTION = "Which object is the arrow pointing at?\n{opts}\nAnswer with the letter."


# ----------------------------------------------------------------------------- geometry
def slot_xy(k, n, r):
    a = -math.pi / 2 + 2 * math.pi * k / n
    return (C[0] + r * math.cos(a), C[1] + r * math.sin(a))


def unit(p, q):
    d = math.dist(p, q)
    return ((q[0] - p[0]) / d, (q[1] - p[1]) / d)


_objs = {}


def obj_img(obj_dir, name):
    if (obj_dir, name) not in _objs:
        im = G.trimmed(obj_dir, name)
        s = OBJ / max(im.size)
        _objs[(obj_dir, name)] = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.LANCZOS)
    return _objs[(obj_dir, name)]


def boxes(names, n, r, obj_dir):
    out = []
    for k in range(n):
        im = obj_img(obj_dir, names[k])
        x, y = slot_xy(k, n, r)
        out.append((x - im.width / 2, y - im.height / 2, x + im.width / 2, y + im.height / 2))
    return out


def arrow_mask(tail, aim, length):
    layer = Image.new("L", (S, S), 0)
    draw_arrow(layer, tail, aim, length, ARROW_K, color=255)
    return np.asarray(layer) > 0


def hits(mask, box, allow=False):
    if allow:
        return False
    x0, y0, x1, y1 = (int(max(0, box[0] - MARGIN)), int(max(0, box[1] - MARGIN)),
                      int(min(S, box[2] + MARGIN)), int(min(S, box[3] + MARGIN)))
    return bool(mask[y0:y1, x0:x1].any())


def in_canvas(p):
    return 0 <= p[0] <= S and 0 <= p[1] <= S


PATH_MARGIN = 12   # px: the tip -> target line must pass at least this far outside every other object's box


def path_clear(tip, tc, bx, t, margin=PATH_MARGIN):
    """True if the segment from the tip to the target's centre stays outside every other object's box
    (dilated by margin), i.e. the first object the arrow's line reaches is the target."""
    L = math.dist(tip, tc)
    for s in np.linspace(0, 1, max(2, int(L // 2))):
        x, y = tip[0] + (tc[0] - tip[0]) * s, tip[1] + (tc[1] - tip[1]) * s
        for k, (x0, y0, x1, y1) in enumerate(bx):
            if k != t and x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin:
                return False
    return True


def pose_centre(n, r, t, length, aim=None):
    aim = aim or slot_xy(t, n, r)
    u = unit(C, aim)
    tail = (C[0] - 0.35 * length * u[0], C[1] - 0.35 * length * u[1])
    return tail, aim


def pose_online(n, r, t, length, gap_frac, half):
    tc = slot_xy(t, n, r)
    u = unit(C, tc)
    d_tip = half + gap_frac * r                       # tip -> target centre
    tip = (tc[0] - d_tip * u[0], tc[1] - d_tip * u[1])
    return (tip[0] - length * u[0], tip[1] - length * u[1]), tc


def pose_beside(n, r, t, f, length, half, bx):  # gen 2: also requires a clear tip -> target line
    """Tip next to the foil, arrow aimed at the target. Searches tip positions around the foil (closest first,
    then nearest to the inward direction) and keeps the first whose arrow clears every object and whose tip is
    much nearer the foil than the target. Returns (tail, aim) or None."""
    fc, tc = slot_xy(f, n, r), slot_xy(t, n, r)
    inward = math.atan2(C[1] - fc[1], C[0] - fc[0])
    for d in (half[f] + BESIDE_GAP + e for e in (0, 10, 20, 30)):
        for da in sorted(range(-180, 180, 5), key=abs):
            a = inward + math.radians(da)
            tip = (fc[0] + d * math.cos(a), fc[1] + d * math.sin(a))
            if not in_canvas(tip) or math.dist(tip, tc) < BESIDE_RATIO * math.dist(tip, fc) or not path_clear(tip, tc, bx, t, BESIDE_CLEAR)                     or any(math.dist(tip, slot_xy(k, n, r)) < NEAREST_MARGIN * math.dist(tip, fc)
                           for k in range(n) if k != f):
                continue
            u = unit(tip, tc)
            tail = (tip[0] - length * u[0], tip[1] - length * u[1])
            if not in_canvas(tail):
                continue
            m = arrow_mask(tail, tc, length)
            if not any(hits(m, bx[k]) for k in range(n)):
                return tail, tc
    return None


def tip_of(tail, aim, length):
    u = unit(tail, aim)
    return (tail[0] + length * u[0], tail[1] + length * u[1])


# ----------------------------------------------------------------------------- conditions
def conditions():
    """(cid, experiments, params). params: n, r, length, pos (centre/online/beside_nb/beside_far/none/gap), gap."""
    out = {}

    def add(exp, n=8, r="M", length="med", pos="centre", gap=None):
        key = (n, r, length, pos, gap)
        cid = f"n{n}_{r}_{length}_{pos}" + (f"_{gap}" if gap else "")
        out.setdefault(key, (cid, [], dict(n=n, r=r, length=length, pos=pos, gap=gap)))[1].append(exp)

    for pos, gap in (("centre", None), ("online", "d20"), ("beside_nb", None), ("beside_far", None)):
        add("E1", pos=pos, gap=gap)
    for g in DIST_GAPS:
        add("E2", pos="online", gap=g)
    for r in RADII:
        add("E3", r=r)
    for n in (8, 10, 12):
        add("E4", n=n)
    for length in LENGTHS:
        add("E5", length=length)
    for r in ("S", "M", "L"):
        for pos, gap in (("centre", None), ("online", "d20"), ("beside_nb", None), ("beside_far", None)):
            add("E6", r=r, pos=pos, gap=gap)
    add("E0", pos="none")
    add("E0", pos="gap")
    return list(out.values())


def base_scene(b, pool, seed):
    rng = random.Random(f"ring-{seed}-{b}")
    names = rng.sample(pool, 12)
    side = 1 if rng.random() < 0.5 else -1
    return names, side


def build(b, names, side, p, obj_dir):
    """Returns (image, meta) or (None, reason)."""
    n, r, L = p["n"], RADII[p["r"]], LENGTHS[p["length"]]
    t = b % n
    nb = (t + side) % n
    bx = boxes(names, n, r, obj_dir)
    half = [max(x1 - x0, y1 - y0) / 2 for x0, y0, x1, y1 in bx]
    foil, tail, aim = None, None, None
    pos = p["pos"]
    if pos == "centre":
        tail, aim = pose_centre(n, r, t, L)
    elif pos == "gap":
        a, c = slot_xy(t, n, r), slot_xy(nb, n, r)
        tail, aim = pose_centre(n, r, t, L, aim=((a[0] + c[0]) / 2, (a[1] + c[1]) / 2))
    elif pos == "online":
        tail, aim = pose_online(n, r, t, L, DIST_GAPS[p["gap"]], half[t])
    elif pos in ("beside_nb", "beside_far"):
        cands = [nb] if pos == "beside_nb" else [(t + sd * k) % n for k in (n // 2 - 1, n // 2 - 2)
                                                  for sd in (side, -side)]
        for f in cands:
            pose = pose_beside(n, r, t, f, L, half, bx)
            if pose is not None:
                foil, (tail, aim) = f, pose
                break
        if foil is None:
            return None, "no clear beside pose"
    img = Image.new("RGBA", (S, S), (0, 0, 0, 255))
    for k in range(n):
        im = obj_img(obj_dir, names[k])
        img.paste(im, (int(bx[k][0]), int(bx[k][1])), im)
    meta = {"n": n, "radius": r, "length": L, "target_slot": t, "neighbour_slot": nb, "foil_slot": foil,
            "names": names[:n]}
    if tail is not None:
        m = arrow_mask(tail, aim, L)
        allow_t = pos == "online" and p["gap"] == "d0"
        for k in range(n):
            if hits(m, bx[k], allow=(allow_t and k == t)):
                return None, f"arrow overlaps slot {k}"
        if not in_canvas(tail):
            return None, "tail off canvas"
        if pos != "gap" and not path_clear(tip_of(tail, aim, L), slot_xy(t, n, r), bx, t):
            return None, "line from tip to target crosses another object"
        layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        draw_arrow(layer, tail, aim, L, ARROW_K, color=ARROW_COLOR)
        img.alpha_composite(layer)
        tip = tip_of(tail, aim, L)
        u = unit(tail, aim)
        geo = []
        for k in range(n):
            q = slot_xy(k, n, r)
            v = unit(tip, q)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))))
            geo.append({"angle": round(ang, 2), "tip_dist": round(math.dist(tip, q), 1)})
        meta.update(tail=[round(x, 1) for x in tail], tip=[round(x, 1) for x in tip], geo=geo,
                    tip_nearest_slot=int(np.argmin([g["tip_dist"] for g in geo])))
    return img.convert("RGB"), meta


def prompts(b, meta, seed):
    """[(format, rotation, [slots in option order])]."""
    n, t, nb = meta["n"], meta["target_slot"], meta["neighbour_slot"]
    comp = meta["foil_slot"] if meta["foil_slot"] is not None else nb
    out = [("2way", 0, [t, comp]), ("2way", 1, [comp, t])]
    three = [(t - 1) % n, t, (t + 1) % n]
    random.Random(f"ring3-{seed}-{b}").shuffle(three)
    for k in range(3):
        out.append(("3way", k, three[k:] + three[:k]))
    order = list(range(n))
    random.Random(f"ringN-{seed}-{b}-{n}").shuffle(order)
    for k, off in enumerate((0, n // 3, (2 * n) // 3)):
        out.append(("nway", k, order[off:] + order[:off]))
    return out


# ----------------------------------------------------------------------------- main
def filter_conds(conds, only):
    keep = {x for x in only.split(",") if x}
    return [c for c in conds if not keep or c[2]["pos"] in keep]


def render_only(args, pool):
    os.makedirs(args.out_dir, exist_ok=True)
    conds = filter_conds(conditions(), args.only)
    fails = {}
    for b in range(args.base_start, args.base_end):
        names, side = base_scene(b, pool, args.seed)
        for cid, exps, p in conds:
            img, meta = build(b, names, side, p, args.obj_dir)
            if img is None:
                fails[cid] = fails.get(cid, 0) + 1
                continue
            if b < args.base_start + args.save_images:
                img.save(os.path.join(args.out_dir, f"b{b:03d}_{cid}.png"))
    print(f"{len(conds)} conditions; failures by condition: {fails or 'none'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen3vl-8b")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--out", default="results_ring")
    p.add_argument("--obj_dir", "--kang_obj_dir", dest="obj_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base_start", type=int, default=0)
    p.add_argument("--base_end", type=int, default=20)
    p.add_argument("--render_only", action="store_true")
    p.add_argument("--out_dir", default="", help="--render_only: where to write images")
    p.add_argument("--save_images", type=int, default=2, help="base scenes whose images are saved")
    p.add_argument("--only", default="", help="comma-separated position filter, e.g. beside_nb,beside_far")
    p.add_argument("--tag", default="", help="output file infix, e.g. _gen2beside")
    args = p.parse_args()
    pool = G.pool(args.obj_dir)
    if args.render_only:
        return render_only(args, pool)

    import torch
    from deixis.model import VLM
    vlm = VLM(args.model, device=args.device, dtype=args.dtype)
    letter_ids = {L: vlm.answer_ids(L) for L in LETTERS}
    od = os.path.join(args.out, args.model.replace("/", "_"), "ring")
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"rows{args.tag}_{args.base_start:03d}_{args.base_end:03d}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                done.add((r["base"], r["cid"], r["format"], r["rot"]))
    img_dir = os.path.join(od, "examples" + args.tag)
    os.makedirs(img_dir, exist_ok=True)
    conds = filter_conds(conditions(), args.only)
    from tqdm import tqdm
    with open(path, "a") as fh:
        for b in tqdm(range(args.base_start, args.base_end), desc="ring"):
            names, side = base_scene(b, pool, args.seed)
            for cid, exps, cp in conds:
                img, meta = build(b, names, side, cp, args.obj_dir)
                if img is None:
                    fh.write(json.dumps({"base": b, "cid": cid, "format": "skip", "rot": 0, "reason": meta, "gen": GEN}) + "\n")
                    continue
                if b < args.save_images:
                    img.save(os.path.join(img_dir, f"b{b:03d}_{cid}.png"))
                for fmt, rot, slots in prompts(b, meta, args.seed):
                    if (b, cid, fmt, rot) in done:
                        continue
                    opts = "\n".join(f"{LETTERS[i]}) {meta['names'][s]}" for i, s in enumerate(slots))
                    enc = vlm.encode(img, QUESTION.format(opts=opts))
                    with torch.no_grad():
                        lg = vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    lp = torch.log_softmax(lg, -1)
                    scores = [float(torch.logsumexp(lp[letter_ids[LETTERS[i]]], 0)) for i in range(len(slots))]
                    row = {"base": b, "cid": cid, "gen": GEN, "exps": exps, **cp, "format": fmt, "rot": rot, "slots": slots,
                           "options": [meta["names"][s] for s in slots], "logp": [round(x, 4) for x in scores],
                           "pick_slot": slots[int(np.argmax(scores))],
                           "target_slot": meta["target_slot"], "neighbour_slot": meta["neighbour_slot"],
                           "foil_slot": meta["foil_slot"], "side": side,
                           "tip_nearest_slot": meta.get("tip_nearest_slot"),
                           "geo": [meta["geo"][s] for s in slots] if "geo" in meta else None,
                           "letter_mass": round(float(np.exp(scores).sum()), 4)}
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
    print("wrote", path)


if __name__ == "__main__":
    main()
