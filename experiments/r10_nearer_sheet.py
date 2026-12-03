"""R10: by-eye check of the "which object is nearer the fingertip" split used in r8/r9 (CPU only).

For frames from an r8 result file, draws the detected fingertip (red dot), the target box (green; annotated in this
frame) and the other object's box (red; annotated in ANOTHER frame of the same scene, which assumes the mounted camera
did not move), with lines from the fingertip to both box centres. Writes contact sheets of --per tiles to
<out_dir>/nearer_check_<k>.jpg, other-nearer frames first. Check: does the red box sit on a real object, and does
"nearer" match what you see?
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw

from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center


def font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--split", default="test")
    p.add_argument("--r8", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_side", type=int, default=1024)
    p.add_argument("--n", type=int, default=20, help="other-nearer frames to draw (plus the same number target-nearer)")
    p.add_argument("--per", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = json.load(open(args.r8))["rows"]
    yr = YouRefIt(args.zip)
    refs = {r.id: r for r in yr.refs(args.split)}
    rng = random.Random(args.seed)
    far = [r for r in rows if r["tip_to_target"] >= r["tip_to_other"]]
    near = [r for r in rows if r["tip_to_target"] < r["tip_to_other"]]
    pick = rng.sample(far, min(args.n, len(far))) + rng.sample(near, min(args.n, len(near)))
    tiles, index = [], []
    for k, r in enumerate(pick):
        a, b = refs[r["id"]], refs[r["other_id"]]
        img, s = yr.image(a, args.max_side)
        d = ImageDraw.Draw(img)
        ta, tb = [v * s for v in a.bbox], [v * s for v in b.bbox]
        t = r["tip"]
        d.rectangle(ta, outline=(0, 200, 0), width=5)
        d.rectangle(tb, outline=(230, 30, 30), width=5)
        d.line([tuple(t), center(ta)], fill=(0, 200, 0), width=3)
        d.line([tuple(t), center(tb)], fill=(230, 30, 30), width=3)
        d.ellipse((t[0] - 9, t[1] - 9, t[0] + 9, t[1] + 9), fill=(255, 0, 0), outline=(255, 255, 255), width=2)
        lab = "OTHER nearer" if r["tip_to_target"] >= r["tip_to_other"] else "target nearer"
        d.rectangle((0, 0, img.width, 64), fill=(0, 0, 0))
        d.text((10, 8), f"#{k} {lab} | green: {r['target']} | red: {r['other']}", fill=(255, 255, 0), font=font(34))
        img.thumbnail((640, 640)); tiles.append(img)
        index.append({"n": k, "id": r["id"], "other_id": r["other_id"], "label": lab})
    for page in range(0, len(tiles), args.per):
        chunk = tiles[page:page + args.per]
        cols = 4; rws = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 640, rws * 640), (20, 20, 20))
        for j, t in enumerate(chunk):
            sheet.paste(t, ((j % cols) * 640, (j // cols) * 640))
        out = os.path.join(args.out_dir, f"nearer_check_{page // args.per}.jpg")
        sheet.save(out, quality=85)
        print(f"saved {out}")
    json.dump(index, open(os.path.join(args.out_dir, "nearer_check_index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
