"""R11: robustness of the real-photo headline numbers (CPU only; reads r8 result files, writes nothing but a JSON).

The "other object nearer the fingertip" split in r8/r9 used box CENTRES and a box from another frame of the same scene.
Here the split is recomputed three ways:
  centre   : as before (tip -> box centre)
  edge     : tip -> nearest point of each box
  edge_clean: edge, dropping frames whose other-object box covers > --max_area of the image or overlaps the target box
For each split and each condition file (base r8, --extra, --reft F2, any others given), accuracy on other-nearer and
target-nearer frames with 95% bootstrap CIs (frame-level resampling, --boot draws).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center


def box_dist(p, b):
    return math.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3]))


def overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def ci(v, boot, rng):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    bs = [rng.choice(v, len(v)).mean() for _ in range(boot)]
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), len(v)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--split", default="test")
    p.add_argument("--files", nargs="+", required=True, help="r8 result JSONs (rows with res, tip, id, other_id)")
    p.add_argument("--max_side", type=int, default=1024)
    p.add_argument("--max_area", type=float, default=0.15)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    yr = YouRefIt(args.zip)
    refs = {r.id: r for r in yr.refs(args.split)}
    rng = np.random.default_rng(0)
    out = {}
    for f in args.files:
        rows = json.load(open(f))["rows"]
        conds = sorted({k for r in rows for k in r["res"] if k.startswith("gesture|")})
        res = {}
        for r in rows:
            a, b = refs[r["id"]], refs[r["other_id"]]
            if not a.size or not a.size[0]:
                yr.image(a, None)
            W, H = a.size
            s = min(1.0, args.max_side / max(W, H))
            ta, tb = [v * s for v in a.bbox], [v * s for v in b.bbox]
            t = r["tip"]
            area = (tb[2] - tb[0]) * (tb[3] - tb[1]) / (W * s * H * s)
            r["_split"] = {
                "centre": math.dist(t, center(ta)) >= math.dist(t, center(tb)),
                "edge": box_dist(t, ta) >= box_dist(t, tb),
                "edge_clean": (box_dist(t, ta) >= box_dist(t, tb)) if (area <= args.max_area and not overlap(ta, tb)) else None,
            }
        for split in ("centre", "edge", "edge_clean"):
            for c in conds:
                oth = [r["res"][c] > 0 for r in rows if r["_split"][split] is True and c in r["res"]]
                tgt = [r["res"][c] > 0 for r in rows if r["_split"][split] is False and c in r["res"]]
                res[f"{split}|{c}"] = {"other_nearer": ci(oth, args.boot, rng), "target_nearer": ci(tgt, args.boot, rng)}
        out[os.path.basename(f)] = res
        print(f"== {os.path.basename(f)}")
        for split in ("centre", "edge", "edge_clean"):
            for c in conds:
                v = res[f"{split}|{c}"]
                print(f"  {split:10s} {c:30s} other-nearer {v['other_nearer']}  target-nearer {v['target_nearer']}")
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"saved {args.out}  (values: [mean, ci_low, ci_high, n])")


if __name__ == "__main__":
    main()
