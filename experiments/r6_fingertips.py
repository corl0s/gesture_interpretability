"""R6: fingertip and index-finger ray on real YouRefIt frames (MediaPipe Hands), with validation and example renders.

Replaces the withdrawn elbow->wrist ray (Keypoint R-CNN), which hit the target within 15 deg only 18% of the time.
For each frame:
  - MediaPipe Hands (static images, up to 4 hands) on the full frame, plus on 512-px crops around each wrist from
    people_<split>.json when --people is given (hands are small in YouRefIt frames);
  - the pointing hand = the hand whose index finger is most extended relative to its other fingers;
  - fingertip = index TIP (landmark 8); three candidate rays: MCP->TIP (5->8), PIP->TIP (6->8), WRIST->TIP (0->8).
Validation (needs no model): angle between each ray and the direction tip->target-box centre, and whether the ray
(as a half-line) passes through the target box widened by 6%. Frames whose chosen ray hits the box are "validated"
and are the only ones later scripts use.
Outputs <out>/yourefit/fingertips_<split>.json and, with --render N, a contact sheet of N hits and N misses
(fingertips_<split>_examples.jpg) to check the rays by eye before using them.
CPU only; reads the zip only (no extraction). Needs mediapipe (legacy solutions API, e.g. mediapipe==0.10.14).
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center

RAYS = {"mcp_tip": (5, 8), "pip_tip": (6, 8), "wrist_tip": (0, 8)}


def ext_score(lm):
    """Index extension minus the mean extension of the other three fingers (tip-to-MCP over MCP-to-wrist)."""
    d = lambda a, b: math.dist(lm[a], lm[b])
    palm = d(0, 9) + 1e-6
    idx = d(5, 8) / palm
    others = np.mean([d(9, 12), d(13, 16), d(17, 20)]) / palm
    return float(idx - others)


def ray_hits_box(p0, p1, box, widen=0.06):
    """Half-line from p1 in direction p1-p0 intersects the widened box (slab test)."""
    x0, y0, x1, y1 = box
    wx, wy = (x1 - x0) * widen, (y1 - y0) * widen
    x0, x1, y0, y1 = x0 - wx, x1 + wx, y0 - wy, y1 + wy
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return False
    tmin, tmax = 0.0, float("inf")
    for o, d, lo, hi in ((p1[0], dx, x0, x1), (p1[1], dy, y0, y1)):
        if abs(d) < 1e-9:
            if not lo <= o <= hi:
                return False
        else:
            t1, t2 = (lo - o) / d, (hi - o) / d
            tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    return tmin <= tmax


def angle_to(p0, p1, q):
    a = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    b = math.atan2(q[1] - p1[1], q[0] - p1[0])
    return abs((math.degrees(b - a) + 180) % 360 - 180)


def detect(hands, img, offset=(0, 0), scale=1.0):
    res = hands.process(np.asarray(img.convert("RGB")))
    out = []
    if not res.multi_hand_landmarks:
        return out
    W, H = img.size
    for lms, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
        lm = [[offset[0] + p.x * W / scale, offset[1] + p.y * H / scale] for p in lms.landmark]
        out.append({"lm": lm, "side": hd.classification[0].label, "score": float(hd.classification[0].score)})
    return out


def dedup(hs, tol=30.0):
    keep = []
    for h in sorted(hs, key=lambda h: -h["score"]):
        if all(math.dist(h["lm"][0], k["lm"][0]) > tol for k in keep):
            keep.append(h)
    return keep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results_scaled")
    p.add_argument("--people", default="", help="people_<split>.json from r_people.py (wrist crops)")
    p.add_argument("--n", type=int, default=0, help="frames (0 = all)")
    p.add_argument("--min_conf", type=float, default=0.3)
    p.add_argument("--render", type=int, default=0, help="hits and misses to draw on the contact sheet")
    p.add_argument("--seed", type=int, default=0)
    args, _ = p.parse_known_args()
    import mediapipe as mp
    od = os.path.join(args.out, "yourefit"); os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"fingertips_{args.split}.json")
    yr = YouRefIt(args.zip)
    refs = yr.refs(args.split)
    if args.n:
        refs = random.Random(args.seed).sample(refs, min(args.n, len(refs)))
    people = json.load(open(args.people)) if args.people else {}
    rows = json.load(open(path)) if os.path.exists(path) else {}
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=4, min_detection_confidence=args.min_conf)
    for i, r in enumerate(refs):
        if r.id in rows:
            continue
        img, s = yr.image(r, max_side=None)
        hs = detect(hands, img)
        person = people.get(r.id) or {}
        if person.get("kpts"):
            for kp in person["kpts"][9:11]:  # COCO wrists (original pixels; the wrist is a crop centre only)
                cx, cy = kp[0], kp[1]
                x0, y0 = max(0, int(cx - 256)), max(0, int(cy - 256))
                crop = img.crop((x0, y0, min(img.width, x0 + 512), min(img.height, y0 + 512)))
                big = crop.resize((crop.width * 2, crop.height * 2))
                hs += detect(hands, big, offset=(x0, y0), scale=2.0)
        hs = dedup(hs)
        row = {"n_hands": len(hs), "hands": hs}
        if hs:
            k = max(range(len(hs)), key=lambda j: ext_score(hs[j]["lm"]))
            lm = hs[k]["lm"]; box = r.bbox; tc = center(box)
            row.update(pick=k, ext=ext_score(lm), tip=lm[8], rays={
                name: {"angle": angle_to(lm[a], lm[b], tc), "hits": ray_hits_box(lm[a], lm[b], box)}
                for name, (a, b) in RAYS.items()})
        rows[r.id] = row
        if (i + 1) % 50 == 0:
            json.dump(rows, open(path, "w")); print(f"{i + 1}/{len(refs)}", flush=True)
    json.dump(rows, open(path, "w"))
    det = [v for v in rows.values() if v.get("n_hands")]
    print(f"frames {len(rows)}  with a hand {len(det)} ({len(det) / max(1, len(rows)):.3f})")
    for name in RAYS:
        ang = np.array([v["rays"][name]["angle"] for v in det])
        hit = np.mean([v["rays"][name]["hits"] for v in det]) if det else float("nan")
        print(f"{name:10s} hits box {hit:.3f}  within 15deg {np.mean(ang <= 15):.3f}  30deg {np.mean(ang <= 30):.3f}"
              f"  median angle {np.median(ang):.1f}")
    if args.render:
        render(yr, rows, os.path.join(od, f"fingertips_{args.split}_examples.jpg"), args.render, args.seed)


def render(yr, rows, path, k, seed):
    from PIL import ImageDraw
    rng = random.Random(seed)
    det = [i for i, v in rows.items() if v.get("n_hands")]
    hits = [i for i in det if rows[i]["rays"]["mcp_tip"]["hits"]]
    miss = [i for i in det if not rows[i]["rays"]["mcp_tip"]["hits"]]
    pick = rng.sample(hits, min(k, len(hits))) + rng.sample(miss, min(k, len(miss)))
    tiles = []
    for i in pick:
        r = yr.ref(i); img, _ = yr.image(r, max_side=None); img = img.convert("RGB")
        d = ImageDraw.Draw(img); v = rows[i]; lm = v["hands"][v["pick"]]["lm"]
        d.rectangle(r.bbox, outline=(0, 200, 0), width=6)
        for h in v["hands"]:
            for x, y in h["lm"]:
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(80, 160, 255))
        a, b = lm[5], lm[8]
        L = math.dist(a, b) + 1e-6
        far = (b[0] + (b[0] - a[0]) / L * 4000, b[1] + (b[1] - a[1]) / L * 4000)
        d.line([tuple(b), far], fill=(255, 220, 0), width=5)
        d.ellipse((b[0] - 10, b[1] - 10, b[0] + 10, b[1] + 10), fill=(255, 0, 0))
        tag = "HIT" if v["rays"]["mcp_tip"]["hits"] else "MISS"
        from PIL import ImageFont
        try:
            fnt = ImageFont.load_default(size=44)
        except TypeError:
            fnt = ImageFont.load_default()
        d.rectangle((0, 0, img.width, 70), fill=(0, 0, 0))
        d.text((20, 12), f"{i}  {tag}  angle {v['rays']['mcp_tip']['angle']:.0f}", fill=(255, 255, 0), font=fnt)
        img.thumbnail((640, 640)); tiles.append(img)
    from PIL import Image
    cols = 4; rows_n = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 640, rows_n * 640), (20, 20, 20))
    for j, t in enumerate(tiles):
        sheet.paste(t, ((j % cols) * 640, (j // cols) * 640))
    sheet.save(path, quality=85)
    print(f"saved {path} ({len(hits)} hits, {len(miss)} misses; first {min(k, len(hits))} tiles are hits)")


if __name__ == "__main__":
    main()
