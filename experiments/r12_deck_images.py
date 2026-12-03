"""R12: export annotated example images for slides (CPU only; no model).

Synthetic (the stimuli used in b3/b5): one scene rendered with the photo hand at far / touch / foil_side and the
arrow at foil_side, plus a region overlay (fingertip disc, hand, target, foil) of the foil_side image.
Real (the r8 YouRefIt frames): frames drawn with the target box (green), the other object's box (red), the MediaPipe
fingertip and its knuckle->tip ray, the fingertip disc used for knockout/steering (cyan) and the size-matched random
disc (white, dashed). Picks other-nearer frames the base model got wrong (and, with --r8_reft, that the rank-1 edit
fixed) plus target-nearer frames it got right.

Writes PNGs and an index.json to --out_dir. Reads the YouRefIt zip in place (nothing extracted).
"""
import argparse
import json
import math
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deixis import gesture as G  # noqa: E402
from deixis.stimuli import _unit  # noqa: E402
from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center, same_scene_pairs  # noqa: E402

GREEN, RED, CYAN, YELLOW, WHITE = (60, 200, 90), (235, 50, 50), (0, 220, 255), (255, 220, 0), (255, 255, 255)


def font(n):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def label(d, xy, txt, color, n=22):
    f = font(n)
    x, y = xy
    bb = d.textbbox((x, y), txt, font=f)
    d.rectangle((bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3), fill=(0, 0, 0))
    d.text((x, y), txt, fill=color, font=f)


def dashed_circle(d, c, r, color, w=3, n=24):
    for k in range(n):
        if k % 2:
            continue
        a0, a1 = 360 * k / n, 360 * (k + 1) / n
        d.arc((c[0] - r, c[1] - r, c[0] + r, c[1] + r), a0, a1, fill=color, width=w)


def synthetic(args):
    hands = json.load(open(os.path.join(args.hand_dir, "hands.json")))
    hands = [x for x in sorted(hands) if x not in set(filter(None, args.exclude_hands.split(",")))]
    names = G.pool(args.kang_obj_dir)
    out = []
    for si in range(args.scene, args.scene + 50):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=5, seed=args.seed,
                          reaches=(None, "touch"))
        for origin, ts in sc.valid.items():
            for t in ts:
                for f in range(len(sc.objects)):
                    if f == t:
                        continue
                    pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
                    if pose is None:
                        continue
                    tb = G.obj_box(args.kang_obj_dir, *sc.objects[t])
                    fb = G.obj_box(args.kang_obj_dir, *sc.objects[f])
                    tn, fn = sc.objects[t][0], sc.objects[f][0]
                    imgs = {
                        "syn_far": G.render(sc, origin, t, "photo", args.kang_obj_dir, args.hand_dir),
                        "syn_touch": G.render(sc, origin, t, "photo", args.kang_obj_dir, args.hand_dir, reach="touch"),
                        "syn_foil": G.render(sc, origin, t, "photo", args.kang_obj_dir, args.hand_dir, pose=pose),
                        "syn_arrow_foil": G.render(sc, origin, t, "arrow", args.kang_obj_dir, args.hand_dir, pose=pose),
                    }
                    base, aim = pose
                    ux, uy = _unit(base, aim)
                    tip = (base[0] + ux * G.LEN, base[1] + uy * G.LEN)
                    for k, im in imgs.items():
                        d = ImageDraw.Draw(im)
                        d.rectangle(tb, outline=GREEN, width=4)
                        d.rectangle(fb, outline=RED, width=4)
                        label(d, (tb[0], max(0, tb[1] - 30)), f"pointed at: {tn}", GREEN)
                        label(d, (fb[0], max(0, fb[1] - 30)), f"other: {fn}", RED)
                        im.save(os.path.join(args.out_dir, f"{k}.png"))
                    # region overlay on the foil_side photo image (regions used in patching / knockout)
                    im = G.render(sc, origin, t, "photo", args.kang_obj_dir, args.hand_dir, pose=pose)
                    d = ImageDraw.Draw(im)
                    m = G.cue_mask("photo", base, aim, sc.hand, args.hand_dir)
                    ys, xs = m.nonzero()
                    d.rectangle((xs.min(), ys.min(), xs.max(), ys.max()), outline=YELLOW, width=3)
                    R = args.syn_tip_r
                    d.ellipse((tip[0] - R, tip[1] - R, tip[0] + R, tip[1] + R), outline=CYAN, width=4)
                    d.rectangle(tb, outline=GREEN, width=4)
                    d.rectangle(fb, outline=RED, width=4)
                    d.line((tip, aim), fill=WHITE, width=2)
                    label(d, (xs.min(), max(0, ys.min() - 30)), "hand", YELLOW)
                    label(d, (tip[0] + R + 4, tip[1] - 12), "fingertip", CYAN)
                    im.save(os.path.join(args.out_dir, "syn_regions.png"))
                    out.append({"scene": si, "origin": origin, "target": tn, "foil": fn, "hand": sc.hand})
                    return out
    return out


def real(args):
    from experiments.r8_real_mech import select_hands
    yr = YouRefIt(args.zip)
    refs_l = yr.refs(args.split)
    refs = {r.id: r for r in refs_l}
    tips = json.load(open(args.tips))
    people = json.load(open(args.people)) if args.people else {}
    hands, _ = select_hands(tips, refs, people, args.max_angle, args.min_ext)
    rows = {r["id"]: r for r in json.load(open(args.r8))["rows"]}
    fixed = {}
    if args.r8_reft:
        fixed = {r["id"]: r for r in json.load(open(args.r8_reft))["rows"]}
    key = "gesture|base"

    def ok(r, k=key):
        return k in r["res"] and r["res"][k] > 0

    cand_wrong, cand_right = [], []
    for i, r in rows.items():
        if key not in r["res"] or i not in hands:
            continue
        other_nearer = r["tip_to_other"] < r["tip_to_target"]
        if other_nearer and not ok(r):
            score = 1 if (i in fixed and ok(fixed[i])) else 0
            cand_wrong.append((-score, i))
        elif not other_nearer and ok(r):
            cand_right.append((0, i))
    rng = random.Random(args.seed)
    rng.shuffle(cand_wrong)
    rng.shuffle(cand_right)
    pick = [("wrong", i) for _, i in sorted(cand_wrong, key=lambda x: x[0])[:args.n_wrong]]
    pick += [("right", i) for _, i in cand_right[:args.n_right]]
    out = []
    for kind, i in pick:
        r = rows[i]
        a = refs[i]
        b = refs[r["other_id"]]
        img, s = yr.image(a, args.max_side)
        img = img.convert("RGB")
        d = ImageDraw.Draw(img)
        ta, tb = [v * s for v in a.bbox], [v * s for v in b.bbox]
        lmk = hands[i]
        tip = (lmk[8][0] * s, lmk[8][1] * s)
        mcp = (lmk[5][0] * s, lmk[5][1] * s)
        R = args.tip_frac * max(img.size)
        # same random disc as r8 (same seed scheme)
        hx = [x * s for x, _ in lmk]
        hy = [y * s for _, y in lmk]
        hand_box = (min(hx), min(hy), max(hx), max(hy))
        rr = random.Random(f"{args.seed}-{i}")
        spot = None
        for _ in range(200):
            c = (rr.uniform(R, img.width - R), rr.uniform(R, img.height - R))
            disc = (c[0] - R, c[1] - R, c[0] + R, c[1] + R)
            if math.dist(c, tip) > 3 * R and not any(
                    not (disc[2] <= bx[0] or bx[2] <= disc[0] or disc[3] <= bx[1] or bx[3] <= disc[1])
                    for bx in (ta, tb, hand_box)):
                spot = c
                break
        d.rectangle(ta, outline=GREEN, width=5)
        d.rectangle(tb, outline=RED, width=5)
        ux, uy = _unit(mcp, tip)
        L = max(img.size)
        d.line((mcp, (tip[0] + ux * L, tip[1] + uy * L)), fill=YELLOW, width=3)
        d.ellipse((tip[0] - R, tip[1] - R, tip[0] + R, tip[1] + R), outline=CYAN, width=4)
        d.ellipse((tip[0] - 5, tip[1] - 5, tip[0] + 5, tip[1] + 5), fill=YELLOW)
        if spot:
            dashed_circle(d, spot, R, WHITE)
        label(d, (ta[0], max(0, ta[1] - 32)), f"pointed at: {r['target']}", GREEN)
        label(d, (tb[0], max(0, tb[1] - 32)), f"other: {r['other']}", RED)
        ans = r["target"] if ok(r) else r["other"]
        line = f"model: {ans}"
        if i in fixed:
            line += f"   with fix: {r['target'] if ok(fixed[i]) else r['other']}"
        label(d, (10, img.height - 40), line, WHITE, 26)
        name = f"real_{kind}_{len([o for o in out if o['kind'] == kind])}.png"
        img.save(os.path.join(args.out_dir, name))
        out.append({"file": name, "kind": kind, "id": i, "target": r["target"], "other": r["other"],
                    "base_ld": r["res"][key], "fix_ld": fixed[i]["res"][key] if i in fixed else None})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kang_obj_dir", default="")
    p.add_argument("--hand_dir", default="")
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--scene", type=int, default=300)
    p.add_argument("--syn_tip_r", type=float, default=36.0)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--split", default="train")
    p.add_argument("--tips", default="")
    p.add_argument("--people", default="")
    p.add_argument("--r8", default="", help="r8 base result JSON for --split")
    p.add_argument("--r8_reft", default="", help="r8 --reft F2 --only_base result JSON for --split (optional)")
    p.add_argument("--max_side", type=int, default=1024)
    p.add_argument("--max_angle", type=float, default=20.0)
    p.add_argument("--min_ext", type=float, default=0.25)
    p.add_argument("--tip_frac", type=float, default=64 / 896)
    p.add_argument("--n_wrong", type=int, default=4)
    p.add_argument("--n_right", type=int, default=2)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    idx = {}
    if args.kang_obj_dir and args.hand_dir:
        idx["synthetic"] = synthetic(args)
    if args.tips and args.r8:
        idx["real"] = real(args)
    json.dump(idx, open(os.path.join(args.out_dir, "index.json"), "w"), indent=1)
    print(json.dumps(idx, indent=1))


if __name__ == "__main__":
    main()
