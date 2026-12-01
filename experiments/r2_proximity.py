"""R2: analyse real-image pointing choices by hand proximity and ray direction.

Ground-truth boxes are read by ID directly from the read-only YouRefIt zip.  Every
confidence interval is a scene-cluster bootstrap percentile 95% interval.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center, point_in_box


def dist(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])


def box_dist(p, b):
    return math.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3]))


def angle(ray, p):
    (ex, ey), (wx, wy) = ray; ux, uy = wx - ex, wy - ey; vx, vy = p[0] - wx, p[1] - wy
    den = math.hypot(ux, uy) * math.hypot(vx, vy)
    return None if not den else math.degrees(math.acos(max(-1, min(1, (ux * vx + uy * vy) / den))))


def projection(ray, p):
    (ex, ey), (wx, wy) = ray; ux, uy = wx - ex, wy - ey; norm = math.hypot(ux, uy)
    return None if not norm else ((p[0] - wx) * ux + (p[1] - wy) * uy) / norm


def mean_bool(rows, key="correct"):
    return float(np.mean([r[key] for r in rows])) if rows else None


def bootstrap(rows, fn, n, rng):
    scenes = sorted({r["scene"] for r in rows})
    if not scenes: return None
    groups = {s: [r for r in rows if r["scene"] == s] for s in scenes}
    vals = []
    for _ in range(n):
        sample = [r for s in rng.choice(scenes, len(scenes), replace=True) for r in groups[s]]
        value = fn(sample)
        if value is not None and np.isfinite(value): vals.append(value)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def logistic(rows):
    if len(rows) < 3 or len({r["correct"] for r in rows}) < 2: return None
    x = np.asarray([[r["edge_diff"], r["angle_diff"]] for r in rows], float)
    y = np.asarray([r["correct"] for r in rows], float); mu, sd = x.mean(0), x.std(0)
    if np.any(sd == 0): return None
    X = np.column_stack((np.ones(len(x)), (x - mu) / sd)); beta = np.zeros(3); ridge = np.diag([0, 1e-6, 1e-6])
    for _ in range(100):
        pr = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35))); w = np.maximum(pr * (1 - pr), 1e-8)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + ridge, X.T @ (y - pr) - ridge @ beta); beta += step
        if max(abs(step)) < 1e-8: break
    return {"intercept": float(beta[0]), "edge_distance_diff": float(beta[1]), "angle_diff": float(beta[2]),
            "n": len(rows), "standardization": {"mean": mu.tolist(), "sd": sd.tolist()}}


def r1_table(rows, key):
    out = {}
    for d in (True, False):
        for a in (True, False):
            name = f"distance_{'target' if d else 'other'}__angle_{'target' if a else 'other'}"
            sub = [r for r in rows if r[key] == d and r["angle_target"] == a]
            out[name] = {"n": len(sub), "accuracy": mean_bool(sub)}
    for name, pred in (("distance_target", lambda r: r[key]), ("distance_other", lambda r: not r[key]),
                       ("angle_target", lambda r: r["angle_target"]), ("angle_other", lambda r: not r["angle_target"])):
        sub = [r for r in rows if pred(r)]; out[name] = {"n": len(sub), "accuracy": mean_bool(sub)}
    return out


def add_r1_cis(rows, table, key, n, rng):
    for name, val in table.items():
        d = "distance_target" in name
        a = "angle_target" in name
        if name in ("distance_target", "distance_other"):
            fn = lambda x, d=d: mean_bool([r for r in x if r[key] == d])
        elif name in ("angle_target", "angle_other"):
            fn = lambda x, a=a: mean_bool([r for r in x if r["angle_target"] == a])
        else:
            fn = lambda x, d=d, a=a: mean_bool([r for r in x if r[key] == d and r["angle_target"] == a])
        val["accuracy_ci95"] = bootstrap(rows, fn, n, rng)


def r0_metrics(rows):
    parsed = [r for r in rows if r["point"] is not None]; wrong = [r for r in parsed if not r["hit"]]
    def avg(k, xs): return float(np.mean([r[k] for r in xs])) if xs else None
    return {"n": len(rows), "n_parsed": len(parsed), "parse_rate": len(parsed) / len(rows) if rows else None,
            "hit_rate": mean_bool(rows, "hit"), "mean_wrist_to_prediction": avg("wrist_to_point", parsed),
            "mean_wrist_to_target_center": avg("wrist_to_target", rows), "mean_angular_error_deg": avg("angular_error", parsed),
            "n_wrong_parsed": len(wrong), "wrong_closer_to_wrist_than_target": (mean_bool([{ "correct": r["wrist_to_point"] < r["wrist_to_target"]} for r in wrong]) if wrong else None),
            "mean_ray_projection_minus_target": avg("projection_delta", parsed),
            "fraction_prediction_short_of_target": (mean_bool([{ "correct": r["projection_delta"] < 0} for r in parsed]) if parsed else None)}


def add_r0_cis(rows, result, n, rng):
    for key, value in list(result.items()):
        if isinstance(value, float):
            result[key + "_ci95"] = bootstrap(rows, lambda x, k=key: r0_metrics(x).get(k), n, rng)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--r1", required=True, help="R1 *_rows.json")
    p.add_argument("--r0", required=True, help="R0 *_rows.json")
    p.add_argument("--people", required=True, help="people_<split>.json")
    p.add_argument("--zip", default=DEFAULT_ZIP, help="read-only YouRefIt zip")
    p.add_argument("--max_side", type=int, default=1024, help="R0 image max side (must match R0 run)")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    # ray-quality filters (all symmetric in target/other, so they do not pick frames by which object is pointed at)
    p.add_argument("--single_person", action="store_true", help="drop frames with >1 confident person")
    p.add_argument("--no_fallback", action="store_true", help="drop frames whose arm came from the low-confidence fallback")
    p.add_argument("--min_ray_px", type=float, default=0, help="min elbow->wrist length (original px)")
    p.add_argument("--clear_max_angle", type=float, default=0,
                   help="keep frames whose ray is within this many deg of at least one of the two objects (0 = off)")
    p.add_argument("--clear_min_gap", type=float, default=0, help="min |angle_target - angle_other| in deg (0 = off)")
    p.add_argument("--out_tag", default="", help="suffix for the output json (e.g. _clear)")
    args = p.parse_args()
    with open(args.r1) as f: r1_rows = json.load(f)
    with open(args.r0) as f: r0_rows = json.load(f)
    with open(args.people) as f: people = json.load(f)
    yr, refs = YouRefIt(args.zip), {}
    def getref(img_id):
        if img_id not in refs: refs[img_id] = yr.ref(img_id)
        return refs[img_id]

    r1, dropped = [], {"single_person": 0, "no_fallback": 0, "min_ray_px": 0, "clear_max_angle": 0, "clear_min_gap": 0}
    audit = []  # ray quality vs ground truth: the person points at `target` in every frame
    for row in r1_rows:
        for side, own, other, ld in (("x", row["id_x"], row["id_y"], row["ld_x"]),
                                     ("y", row["id_y"], row["id_x"], row["ld_y"])):
            person = people.get(own)
            if not person or not person.get("ray"): continue
            target, foil, ray, wrist = getref(own).bbox, getref(other).bbox, person["ray"], person["ray"][1]
            ta, oa = angle(ray, center(target)), angle(ray, center(foil))
            if ta is None or oa is None: continue
            audit.append(ta)
            if args.single_person and person.get("n_people", 1) > 1:
                dropped["single_person"] += 1; continue
            if args.no_fallback and not math.isfinite(person.get("arm_score", 0.0)):
                dropped["no_fallback"] += 1; continue
            if dist(ray[0], ray[1]) < args.min_ray_px:
                dropped["min_ray_px"] += 1; continue
            if args.clear_max_angle and min(ta, oa) > args.clear_max_angle:
                dropped["clear_max_angle"] += 1; continue
            if args.clear_min_gap and abs(ta - oa) < args.clear_min_gap:
                dropped["clear_min_gap"] += 1; continue
            r1.append({"scene": row["scene"], "pair": row["pair"], "id": own, "side": side,
                       "correct": int(ld > 0), "ld": ld,
                       "edge_target": box_dist(wrist, target) < box_dist(wrist, foil),
                       "center_target": dist(wrist, center(target)) < dist(wrist, center(foil)),
                       "angle_target": ta < oa, "edge_diff": box_dist(wrist, foil) - box_dist(wrist, target),
                       "center_distance_diff": dist(wrist, center(foil)) - dist(wrist, center(target)), "angle_diff": oa - ta})

    r0 = {"gesture": [], "both": []}
    for row in r0_rows:
        cond, person = row.get("cond"), people.get(row.get("id"))
        if cond not in r0 or not person or not person.get("ray"): continue
        if dist(person["ray"][0], person["ray"][1]) == 0: continue  # degenerate ray (elbow == wrist)
        ref = getref(row["id"]); target, ray, wrist = ref.bbox, person["ray"], person["ray"][1]
        point = row.get("point_px")
        # R0 stores coordinates in its resized image. Restore original-pixel coordinates for its ray/box.
        if point is not None:
            _, scale = yr.image(ref, args.max_side)
            point = [point[0] / scale, point[1] / scale]
        tc = center(target)
        item = {"scene": row["scene"], "id": row["id"], "point": point, "hit": bool(point and point_in_box(point, target)),
                "wrist_to_target": dist(wrist, tc)}
        if point is not None:
            item.update({"wrist_to_point": dist(wrist, point), "angular_error": angle(ray, point),
                         "projection_delta": projection(ray, point) - projection(ray, tc)})
        r0[cond].append(item)

    rng = np.random.default_rng(args.seed)
    edge, centre = r1_table(r1, "edge_target"), r1_table(r1, "center_target")
    add_r1_cis(r1, edge, "edge_target", args.bootstrap, rng); add_r1_cis(r1, centre, "center_target", args.bootstrap, rng)
    coef = logistic(r1)
    if coef:
        coef["ci95"] = {k: bootstrap(r1, lambda x, k=k: (logistic(x) or {}).get(k), args.bootstrap, rng)
                        for k in ("intercept", "edge_distance_diff", "angle_diff")}
    r0_result = {}
    for cond, rows in r0.items():
        r0_result[cond] = r0_metrics(rows); add_r0_cis(rows, r0_result[cond], args.bootstrap, rng)
    a = np.asarray(audit, float)
    ray_audit = {"n": int(a.size), "frac_ray_closer_to_target_than_other": float(np.mean([r["angle_target"] for r in r1]))
                 if r1 else None,
                 "frac_target_within_15deg": float(np.mean(a <= 15)) if a.size else None,
                 "frac_target_within_30deg": float(np.mean(a <= 30)) if a.size else None,
                 "frac_target_beyond_60deg": float(np.mean(a > 60)) if a.size else None,
                 "median_angle_to_target_deg": float(np.median(a)) if a.size else None,
                 "note": "every frame's person points at the target, so these measure the elbow->wrist ray's error"}
    filters = {k: getattr(args, k) for k in ("single_person", "no_fallback", "min_ray_px", "clear_max_angle",
                                             "clear_min_gap")}
    result = {"ray_audit": ray_audit, "filters": filters, "dropped": dropped,
              "inputs": {"r1": args.r1, "r0": args.r0, "people": args.people, "zip": args.zip, "r0_max_side": args.max_side},
              "bootstrap": {"n": args.bootstrap, "unit": "scene", "seed": args.seed},
              "r1": {"n_frames_with_ray": len(r1), "accuracy_by_edge_distance_and_angle": edge,
                     "accuracy_by_center_distance_and_angle": centre, "logistic_choice": coef,
                     "definitions": {"choice": "LD > 0", "distance_diff": "other minus target (positive favors target)",
                                     "angle_diff": "other minus target degrees (positive favors target)"}}, "r0": r0_result}
    out = os.path.splitext(args.r1)[0] + f"_proximity{args.out_tag}.json"
    with open(out, "w") as f: json.dump(result, f, indent=2)
    print("ray audit (all frames, before filters):", ray_audit); print("filters:", filters, "dropped:", dropped)
    print("R1 accuracy by edge-distance / ray-angle nearest object")
    for name, value in edge.items():
        acc = value["accuracy"]
        print(f"  {name:42s} n={value['n']:4d} acc={acc if acc is not None else float('nan'):.3f}  ci={value['accuracy_ci95']}")
    print("R1 standardized logistic coefficients:", coef)
    print("R0 point geometry")
    for cond, value in r0_result.items():
        print(f"  {cond}: {value}")
    print(json.dumps(result, indent=2)); print(f"wrote {out}")


if __name__ == "__main__":
    main()
