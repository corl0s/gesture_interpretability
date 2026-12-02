"""R7: real-photo minimal pairs by pasting a distractor object (YouRefIt), for the proximity test on real images.

We cannot move a real hand, so the hand stays and a distractor object moves. For each frame whose index-finger
ray (r6_fingertips.py, MCP->TIP) passes through the annotated target box:
  - distractor = the target-box crop of a frame from ANOTHER scene, with a different target word, pasted with
    feathered edges, its long side matched to the target box (clamped to 6-18% of the image width);
  - CORRUPT: distractor next to the fingertip, off the ray (50-130 deg from the pointing direction), its centre
    0.8-1.4 sizes from the tip;
  - CLEAN: the same distractor, same size, off the ray, as far from the fingertip as the target is (and at least
    3x the corrupt distance);
  - both placements avoid the target box, the pointing hand and the person box (people_<split>.json if given).
The two images differ only in where the distractor sits, so the synthetic analyses (behaviour, region/head patching,
knockout, tip probe) apply unchanged. The question is "<target> or <distractor>", in both orders.
Outputs <out>/yourefit/paste_pairs_<split>/{id}_clean.jpg, {id}_corrupt.jpg, pairs.json, and with --render K a
contact sheet (K pairs; clean left, corrupt right; green = target, red = pasted object, yellow = finger ray).
CPU only; reads the YouRefIt zip only.
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw, ImageFilter

from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center, norm


def overlaps(a, b, pad=0.0):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def off_ray(tip, d, c):
    """Angle (deg) between the pointing direction d and the direction tip -> c."""
    a = math.atan2(d[1], d[0]); b = math.atan2(c[1] - tip[1], c[0] - tip[0])
    return abs((math.degrees(b - a) + 180) % 360 - 180)


def box_at(c, w, h):
    return (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)


def paste(img, crop, box, feather):
    out = img.copy()
    w, h = round(box[2] - box[0]), round(box[3] - box[1])
    cr = crop.resize((w, h), Image.BICUBIC)
    m = Image.new("L", (w, h), 0)
    f = max(1, int(feather))
    ImageDraw.Draw(m).rectangle((f, f, w - 1 - f, h - 1 - f), fill=255)
    m = m.filter(ImageFilter.GaussianBlur(f / 2))
    out.paste(cr, (round(box[0]), round(box[1])), m)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results_scaled")
    p.add_argument("--people", default="")
    p.add_argument("--ray", default="mcp_tip")
    p.add_argument("--n", type=int, default=0, help="max pairs (0 = all validated frames)")
    p.add_argument("--render", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args, _ = p.parse_known_args()
    od = os.path.join(args.out, "yourefit"); pd = os.path.join(od, f"paste_pairs_{args.split}")
    os.makedirs(pd, exist_ok=True)
    tips = json.load(open(os.path.join(od, f"fingertips_{args.split}.json")))
    people = json.load(open(args.people)) if args.people else {}
    yr = YouRefIt(args.zip)
    refs = {r.id: r for r in yr.refs(args.split)}
    rng = random.Random(args.seed)
    valid = sorted(i for i, v in tips.items() if v.get("n_hands") and v["rays"][args.ray]["hits"] and i in refs)
    pool = [r for r in refs.values() if 40 <= min(r.bbox[2] - r.bbox[0], r.bbox[3] - r.bbox[1])
            and 0.4 <= (r.bbox[2] - r.bbox[0]) / max(1.0, r.bbox[3] - r.bbox[1]) <= 2.5]
    print(f"validated frames {len(valid)}; distractor pool {len(pool)}")
    pairs, fails = [], {"no_distractor": 0, "no_corrupt_spot": 0, "no_clean_spot": 0}
    for i in valid:
        if args.n and len(pairs) >= args.n:
            break
        r = refs[i]; v = tips[i]; lm = v["hands"][v["pick"]]["lm"]
        tip = lm[8]; a, b = (5, 8) if args.ray == "mcp_tip" else (6, 8) if args.ray == "pip_tip" else (0, 8)
        d = (lm[b][0] - lm[a][0], lm[b][1] - lm[a][1])
        img, _ = yr.image(r, max_side=None); W, H = img.size
        tw = norm(r.target)
        cands = [q for q in pool if q.scene != r.scene and norm(q.target) and norm(q.target) != tw
                 and norm(q.target).split()[-1] not in tw.split() and tw.split()[-1:] != norm(q.target).split()[-1:]]
        if not cands:
            fails["no_distractor"] += 1; continue
        q = rng.choice(cands)
        qimg, _ = yr.image(q, max_side=None); crop = qimg.crop(tuple(round(x) for x in q.bbox))
        long_t = max(r.bbox[2] - r.bbox[0], r.bbox[3] - r.bbox[1])
        s = min(max(long_t, 0.06 * W), 0.18 * W)
        ar = crop.width / crop.height
        w, h = (s, s / ar) if ar >= 1 else (s * ar, s)
        hx = [x for x, _ in lm]; hy = [y for _, y in lm]
        hand = (min(hx), min(hy), max(hx), max(hy))
        avoid = [r.bbox, hand] + ([tuple(people[i]["box"])] if people.get(i, {}).get("box") else [])
        pad = 0.1 * s
        ok = lambda bx: (bx[0] >= 4 and bx[1] >= 4 and bx[2] <= W - 4 and bx[3] <= H - 4
                         and not any(overlaps(bx, av, pad) for av in avoid))
        corrupt = None
        for R in (0.8, 1.0, 1.2, 1.4):
            for ang in (70, -70, 90, -90, 50, -50, 110, -110, 130, -130):
                th = math.atan2(d[1], d[0]) + math.radians(ang)
                c = (tip[0] + R * s * math.cos(th), tip[1] + R * s * math.sin(th))
                bx = box_at(c, w, h)
                if ok(bx) and off_ray(tip, d, c) >= 50:
                    corrupt = (bx, R); break
            if corrupt:
                break
        if not corrupt:
            fails["no_corrupt_spot"] += 1; continue
        dt = math.dist(tip, center(r.bbox)); dmin = max(3 * corrupt[1] * s, 0.8 * dt)
        best = None
        for gx in range(12):
            for gy in range(8):
                c = ((gx + 0.5) * W / 12, (gy + 0.5) * H / 8)
                bx = box_at(c, w, h); dd = math.dist(tip, c)
                if ok(bx) and dd >= dmin and off_ray(tip, d, c) >= 50:
                    score = abs(dd - dt)
                    if best is None or score < best[0]:
                        best = (score, bx)
        if not best:
            fails["no_clean_spot"] += 1; continue
        clean_img = paste(img, crop, best[1], 0.08 * s); corrupt_img = paste(img, crop, corrupt[0], 0.08 * s)
        clean_img.save(os.path.join(pd, f"{i}_clean.jpg"), quality=95)
        corrupt_img.save(os.path.join(pd, f"{i}_corrupt.jpg"), quality=95)
        pairs.append({"id": i, "target": r.target, "distractor": q.target, "distractor_src": q.id,
                      "target_box": r.bbox, "clean_box": best[1], "corrupt_box": corrupt[0], "tip": tip,
                      "ray_dir": d, "size": [w, h], "W": W, "H": H,
                      "tip_to_corrupt": math.dist(tip, center(corrupt[0])),
                      "tip_to_clean": math.dist(tip, center(best[1])), "tip_to_target": dt})
    json.dump({"pairs": pairs, "fails": fails, "ray": args.ray, "seed": args.seed},
              open(os.path.join(pd, "pairs.json"), "w"), indent=1)
    print(f"pairs {len(pairs)}  fails {fails}")
    if args.render and pairs:
        sheet(pd, pairs, rng.sample(pairs, min(args.render, len(pairs))), os.path.join(od, f"paste_pairs_{args.split}_examples.jpg"))


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def sheet(pd, pairs, pick, path):
    tiles = []
    for pr in pick:
        row = []
        for cond, key in (("clean", "clean_box"), ("corrupt", "corrupt_box")):
            im = Image.open(os.path.join(pd, f"{pr['id']}_{cond}.jpg")).convert("RGB")
            dr = ImageDraw.Draw(im)
            dr.rectangle(pr["target_box"], outline=(0, 200, 0), width=6)
            dr.rectangle(pr[key], outline=(230, 30, 30), width=6)
            t, d = pr["tip"], pr["ray_dir"]; L = math.hypot(*d) + 1e-6
            dr.line([tuple(t), (t[0] + d[0] / L * 4000, t[1] + d[1] / L * 4000)], fill=(255, 220, 0), width=4)
            dr.ellipse((t[0] - 10, t[1] - 10, t[0] + 10, t[1] + 10), fill=(255, 0, 0))
            dr.rectangle((0, 0, im.width, 70), fill=(0, 0, 0))
            dr.text((20, 12), f"{cond.upper()}  target: {pr['target']}  pasted: {pr['distractor']}", fill=(255, 255, 0),
                    font=_font(44))
            im.thumbnail((800, 800)); row.append(im)
        tiles.append(row)
    tw, th = 800, max(t.height for r in tiles for t in r)
    out = Image.new("RGB", (2 * tw + 20, len(tiles) * (th + 20)), (20, 20, 20))
    for k, (a, b) in enumerate(tiles):
        out.paste(a, (0, k * (th + 20))); out.paste(b, (tw + 20, k * (th + 20)))
    out.save(path, quality=85)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
