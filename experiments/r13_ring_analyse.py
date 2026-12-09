"""Analysis for the ring study (r13_ring.py), as pre-registered in notes/ring_study_prereg_2026-12-09.md.

Reads rows_*.jsonl, writes ring_analysis.json and ring_analysis.md next to them. numpy + scipy only.

  accuracy      per (format, condition): prompt-level accuracy, Wilson 95% CI, cluster-bootstrap CI (by base scene)
  H1 (E1)       McNemar (exact) vs the centre condition on base-scene correctness (mean over prompts > .5)
  H2-H5         logistic trend over the factor's levels (0, 1, 2, ...), SEs clustered by base scene
  H6 (E6)       logistic correct ~ beside + radius + beside x radius (one model per beside type), clustered SEs
  H7 (3way)     errors toward the tip-side neighbour vs the other neighbour: exact binomial vs .5
  choice model  conditional logit over the listed options (nway): angle from the arrow (per 45 deg), distance
                from the tip (per 100 px), list position (per option); clustered SEs. Pooled over all arrow
                conditions, and per beside condition (elsewhere the target is both nearest and
                aligned, so the two weights are not separately identifiable).
  Holm correction over the confirmatory tests H1-H4, H6, H7 (per format); H5 exploratory.
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy import optimize, stats

LEVELS = {  # experiment -> ordered condition ids
    "E1": ["n8_M_med_centre", "n8_M_med_online_d20", "n8_M_med_beside_nb", "n8_M_med_beside_far"],
    "E2": ["n8_M_med_online_d0", "n8_M_med_online_d20", "n8_M_med_online_d40", "n8_M_med_online_d60"],
    "E3": ["n8_S_med_centre", "n8_M_med_centre", "n8_L_med_centre"],
    "E4": ["n8_M_med_centre", "n10_M_med_centre", "n12_M_med_centre"],
    "E5": ["n8_M_short_centre", "n8_M_med_centre", "n8_M_long_centre"],
}
HYP = {"E2": "H2", "E3": "H3", "E4": "H4", "E5": "H5"}
FORMATS = ("2way", "3way", "nway")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def boot_ci(by_base, n_boot=2000, seed=0):
    keys = list(by_base)
    if not keys:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    sums = np.array([sum(by_base[k]) for k in keys], float)
    cnts = np.array([len(by_base[k]) for k in keys], float)
    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    acc = sums[idx].sum(1) / cnts[idx].sum(1)
    return (round(float(np.quantile(acc, .025)), 4), round(float(np.quantile(acc, .975)), 4))


def logit_cluster(X, y, groups):
    """Logistic regression with cluster-robust (sandwich) SEs. Returns coef, se, p."""
    X, y = np.asarray(X, float), np.asarray(y, float)

    def nll(b):
        z = X @ b
        return float(np.sum(np.logaddexp(0, z) - y * z))

    def grad(b):
        return X.T @ (1 / (1 + np.exp(-(X @ b))) - y)

    b = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS").x
    p = 1 / (1 + np.exp(-(X @ b)))
    H = (X * (p * (1 - p))[:, None]).T @ X
    sc = X * (y - p)[:, None]
    return _sandwich(b, H, sc, groups)


def _sandwich(b, H, scores, groups):
    G = defaultdict(lambda: np.zeros(len(b)))
    for g, s in zip(groups, scores):
        G[g] += s
    M = sum(np.outer(v, v) for v in G.values())
    nc = len(G)
    Hi = np.linalg.pinv(H)
    V = Hi @ M @ Hi * (nc / max(1, nc - 1))
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    z = np.divide(b, se, out=np.zeros_like(b), where=se > 0)
    return b, se, 2 * stats.norm.sf(np.abs(z))


def clogit_cluster(sets, groups):
    """Conditional logit. sets: list of (F [k x d], chosen index). Cluster-robust SEs."""
    d = sets[0][0].shape[1]

    def parts(b):
        nll, g, H, scores = 0.0, np.zeros(d), np.zeros((d, d)), []
        for F, c in sets:
            u = F @ b
            u = u - u.max()
            p = np.exp(u) / np.exp(u).sum()
            xbar = p @ F
            nll -= math.log(max(p[c], 1e-300))
            s = F[c] - xbar
            scores.append(s)
            g -= s
            D = F - xbar
            H += (D * p[:, None]).T @ D
        return nll, g, H, scores

    b = optimize.minimize(lambda b: parts(b)[0], np.zeros(d), jac=lambda b: parts(b)[1], method="BFGS").x
    _, _, H, scores = parts(b)
    return _sandwich(b, H, scores, groups)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def mcnemar(a, b):
    """Exact McNemar on paired booleans."""
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(n10, n01), n, .5))
    return n10, n01, p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ring_dir", required=True, help="results_ring/<model>/ring")
    args = ap.parse_args()
    rows, skips, skip_rows = [], defaultdict(int), []
    for f in sorted(glob.glob(os.path.join(args.ring_dir, "rows_*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r["format"] == "skip":
                    skip_rows.append(r)
                else:
                    rows.append(r)
    # newest generator version wins per condition (gen 2 re-ran the beside conditions with a clear tip->target line)
    # Only the beside poses differ between generator versions (the other 15 conditions render identical images in
    # gen 1-3), so the version filter applies to beside conditions only.
    newest = defaultdict(int)
    for r in rows:
        if "beside" in r["cid"]:
            newest[r["cid"]] = max(newest[r["cid"]], r.get("gen", 1))
    rows = [r for r in rows if "beside" not in r["cid"] or r.get("gen", 1) == newest[r["cid"]]]
    for k in {(r["base"], r["cid"]) for r in skip_rows
              if "beside" in r["cid"] and r.get("gen", 1) == newest[r["cid"]]}:   # newest generator only
        skips[k[1]] += 1
    seen, uniq = set(), []
    for r in rows:  # pilot and full chunks may overlap
        k = (r["base"], r["cid"], r["format"], r["rot"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    rows = uniq
    for r in rows:
        r["correct"] = r["pick_slot"] == r["target_slot"]
    out = {"generator_version_per_condition": dict(newest), "n_rows": len(rows), "n_base": len({r["base"] for r in rows}), "skipped": dict(skips),
           "letter_mass_median": {f: round(float(np.median([r["letter_mass"] for r in rows if r["format"] == f])), 4)
                                  for f in FORMATS if any(r["format"] == f for r in rows)}}

    by = defaultdict(list)
    for r in rows:
        by[(r["format"], r["cid"])].append(r)

    def base_correct(fmt, cid):
        d = defaultdict(list)
        for r in by[(fmt, cid)]:
            d[r["base"]].append(r["correct"])
        return d

    acc = {}
    for (fmt, cid), rs in sorted(by.items()):
        k, n = sum(r["correct"] for r in rs), len(rs)
        acc.setdefault(fmt, {})[cid] = {"acc": round(k / n, 4), "n_prompts": n, "wilson": wilson(k, n),
                                        "boot_ci": boot_ci(base_correct(fmt, cid)),
                                        "pick_tip_nearest": round(np.mean([r["pick_slot"] == r["tip_nearest_slot"]
                                                                           for r in rs]), 4)
                                        if rs[0]["tip_nearest_slot"] is not None else None}
    out["accuracy"] = acc

    tests = defaultdict(list)  # fmt -> [(name, p, confirmatory, detail)]
    for fmt in FORMATS:
        # H1: E1 positions vs centre
        bc = {c: base_correct(fmt, c) for c in LEVELS["E1"]}
        ref = bc[LEVELS["E1"][0]]
        for c in LEVELS["E1"][1:]:
            common = sorted(set(ref) & set(bc[c]))
            if not common:
                continue
            a = [np.mean(ref[b]) > .5 for b in common]
            b_ = [np.mean(bc[c][b]) > .5 for b in common]
            n10, n01, p = mcnemar(a, b_)
            tests[fmt].append((f"H1 centre vs {c}", p, c.endswith(("beside_nb", "beside_far")),
                               {"centre_only_correct": n10, "other_only_correct": n01, "n_base": len(common)}))
        # H2-H5 trends
        for e, cids in LEVELS.items():
            if e == "E1":
                continue
            X, y, g = [], [], []
            for lev, c in enumerate(cids):
                for r in by[(fmt, c)]:
                    X.append([1.0, lev])
                    y.append(r["correct"])
                    g.append(r["base"])
            if len(set(y)) < 2:
                continue
            b, se, p = logit_cluster(X, y, g)
            tests[fmt].append((f"{HYP[e]} trend {e} ({' < '.join(cids)})", float(p[1]), e != "E5",
                               {"OR_per_level": round(math.exp(b[1]), 4),
                                "CI": [round(math.exp(b[1] - 1.96 * se[1]), 4), round(math.exp(b[1] + 1.96 * se[1]), 4)]}))
        # H6: beside x radius
        for kind in ("beside_nb", "beside_far"):
            X, y, g = [], [], []
            for ri, rk in enumerate("SML"):
                for pos in ("centre", kind):
                    for r in by[(fmt, f"n8_{rk}_med_{pos}")]:
                        bs = 1.0 if pos != "centre" else 0.0
                        X.append([1.0, bs, ri, bs * ri])
                        y.append(r["correct"])
                        g.append(r["base"])
            if len(set(y)) < 2:
                continue
            b, se, p = logit_cluster(X, y, g)
            tests[fmt].append((f"H6 {kind} x radius interaction", float(p[3]), True,
                               {"OR_beside": round(math.exp(b[1]), 4), "OR_radius": round(math.exp(b[2]), 4),
                                "OR_interaction": round(math.exp(b[3]), 4)}))
    # H7: 3way error side
    for c in ("n8_M_med_beside_nb", "n8_M_med_centre"):
        rs = [r for r in by[("3way", c)] if not r["correct"]]
        k = sum(r["pick_slot"] == r["neighbour_slot"] for r in rs)
        n = sum(r["pick_slot"] in (r["neighbour_slot"], (2 * r["target_slot"] - r["neighbour_slot"]) % r["n"])
                for r in rs)
        if n:
            p = stats.binomtest(k, n, .5).pvalue
            tests["3way"].append((f"H7 3way errors to the tip-side neighbour ({c})", float(p),
                                  c.endswith("beside_nb"), {"to_side": k, "of_neighbour_errors": n,
                                                            "share": round(k / n, 4)}))
    res = {}
    for fmt, ts in tests.items():
        conf = [i for i, t in enumerate(ts) if t[2]]
        adj = holm([ts[i][1] for i in conf])
        padj = {i: a for i, a in zip(conf, adj)}
        res[fmt] = [{"test": t[0], "p": round(t[1], 6), "p_holm": round(padj[i], 6) if i in padj else None,
                     "confirmatory": t[2], **t[3]} for i, t in enumerate(ts)]
    out["tests"] = res

    # choice model (nway)
    def cm(filter_fn):
        sets, groups = [], []
        for r in rows:
            if r["format"] != "nway" or r["geo"] is None or not filter_fn(r):
                continue
            F = np.array([[g["angle"] / 45.0, g["tip_dist"] / 100.0, i] for i, g in enumerate(r["geo"])])
            sets.append((F, r["slots"].index(r["pick_slot"])))
            groups.append(r["base"])
        if len(sets) < 20:
            return None
        b, se, p = clogit_cluster(sets, groups)
        names = ["angle_per45deg", "tipdist_per100px", "list_position"]
        return {"n": len(sets), **{n: {"beta": round(float(x), 4), "se": round(float(s), 4), "p": float(q)}
                                   for n, x, s, q in zip(names, b, se, p)},
                "proximity_to_direction_ratio": round(float(b[1] / b[0]), 4) if b[0] != 0 else None}
    out["choice_model"] = {"all_arrow_conditions": cm(lambda r: r["pos"] != "gap"),
                           # per condition only where direction and proximity disagree (identifiable)
                           **{c: cm(lambda r, c=c: r["cid"] == c) for c in
                              ("n8_S_med_beside_nb", "n8_M_med_beside_nb", "n8_L_med_beside_nb",
                               "n8_S_med_beside_far", "n8_M_med_beside_far", "n8_L_med_beside_far")}}

    with open(os.path.join(args.ring_dir, "ring_analysis.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    md = [f"# Ring study analysis ({out['n_base']} base scenes, {out['n_rows']} prompts)", "",
          f"Letter mass (median): {out['letter_mass_median']}; skipped images: {out['skipped'] or 'none'}", ""]
    for fmt in FORMATS:
        if fmt not in acc:
            continue
        md += [f"## {fmt}", "", "| condition | acc | bootstrap CI | picks tip-nearest | n |", "|---|---|---|---|---|"]
        md += [f"| {c} | {v['acc']:.3f} | {v['boot_ci']} | {v['pick_tip_nearest']} | {v['n_prompts']} |"
               for c, v in acc[fmt].items()]
        md += ["", "| test | p | p (Holm) | details |", "|---|---|---|---|"]
        md += [f"| {t['test']} | {t['p']:.3g} | {t['p_holm'] if t['p_holm'] is not None else 'exploratory'} | "
               + ", ".join(f"{k}={v}" for k, v in t.items() if k not in ('test', 'p', 'p_holm', 'confirmatory')) + " |"
               for t in res.get(fmt, [])]
        md.append("")
    md += ["## Choice model (nway)", "", "```", json.dumps(out["choice_model"], indent=1, default=float), "```"]
    with open(os.path.join(args.ring_dir, "ring_analysis.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
