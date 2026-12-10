"""R14: why does Qwen3-VL ignore the arrow's direction? Activation analyses on ring scenes (r13_ring geometry).

Stages (one GPU job each; --stage):
  pairs     Direction-only pairs. Same tip spot, arrow rotated: A aims at the target t, B aims at another object t2.
            kind "beside": the tip sits beside a foil f (gen-3 rules: f clearly nearest, tip->aimed lines clear);
            kind "centre": arrow at the ring centre (no object near the tip), A -> t, B -> t2.
            Scored with the all-objects lettered question (same option order in A and B, 2 rotations). A model
            that follows direction moves probability from t (A) to t2 (B); a proximity-only model does not.
  probe     Random arrows: tip position and angle drawn independently (8 objects, medium ring). Mean hidden vector
            (resid_pre, every layer) over (a) arrow-shaft image tokens, (b) tip-disc tokens, (c) the last position.
            Ridge probes (5-fold CV R2): arrow angle (cos, sin) from each group; control = cubic polynomial of the tip
            position. From the last position: direction (around the ring) of the object the arrow's line reaches
            first ("aimed") vs the object nearest the tip ("nearest"), plus aimed with nearest regressed out.
  patch     On the pairs: copy resid_pre from A into B at one layer for one token group (shaft A|B, tip disc, all
            image, text) and measure m = logp(t) - logp(t2); restored fraction = (m_patch - m_B) / (m_A - m_B).
  knockout  Gen-3 beside_nb / beside_far, centre and on-the-line images: block attention from text queries to
            (tip disc | arrow shaft | size-matched random disc) at layers --ko_layers; nway accuracy + logp(target).
  attn      Eager forward; attention from the last position (and mean over text positions) to tip disc, shaft,
            target box, foil box, other objects, per layer and head.
Outputs: results_ring/<model>/ring_mech/<stage>.json (+ probe_features.npz for a few layers).
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image

import r13_ring as R  # noqa: E402
from deixis import gesture as G  # noqa: E402
from deixis.stimuli import draw_arrow  # noqa: E402

N8, RM, LMED = 8, R.RADII["M"], R.LENGTHS["med"]
TIP_R = 48          # px radius of the tip disc (about 2 x 2 merged tokens at 32 px)


# ----------------------------------------------------------------------------- scenes
def render(names, n, r, tail, aim, length, obj_dir):
    bx = R.boxes(names, n, r, obj_dir)
    img = Image.new("RGBA", (R.S, R.S), (0, 0, 0, 255))
    for k in range(n):
        im = R.obj_img(obj_dir, names[k])
        img.paste(im, (int(bx[k][0]), int(bx[k][1])), im)
    if tail is not None:
        layer = Image.new("RGBA", (R.S, R.S), (0, 0, 0, 0))
        draw_arrow(layer, tail, aim, length, R.ARROW_K, color=R.ARROW_COLOR)
        img.alpha_composite(layer)
    return img.convert("RGB"), bx


def clear_arrow(tail, aim, length, bx, n):
    m = R.arrow_mask(tail, aim, length)
    return R.in_canvas(tail) and not any(R.hits(m, bx[k]) for k in range(n))


def first_hit(tip, u, bx, n, margin=0):
    """Index of the first object box the ray tip + s u (s > 0) enters, or None."""
    for s in np.arange(0, 1300, 3):
        x, y = tip[0] + u[0] * s, tip[1] + u[1] * s
        if not (0 <= x <= R.S and 0 <= y <= R.S):
            return None
        for k, (x0, y0, x1, y1) in enumerate(bx):
            if x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin:
                return k
    return None


def make_pair(b, names, side, kind, obj_dir):
    """Returns dict(t, t2, f, tailA, tailB, tip, aimA, aimB) or None."""
    n, r, L = N8, RM, LMED
    t = b % n
    bx = R.boxes(names, n, r, obj_dir)
    half = [max(x1 - x0, y1 - y0) / 2 for x0, y0, x1, y1 in bx]
    if kind == "beside":
        f = (t + side) % n
        pose = R.pose_beside(n, r, t, f, L, half, bx)
        if pose is None:
            return None
        tailA, aimA = pose
        tip = R.tip_of(tailA, aimA, L)
    else:
        f = None
        tailA, aimA = R.pose_centre(n, r, t, L)
        tip = R.tip_of(tailA, aimA, L)
    ua = R.unit(tip, aimA)
    cands = []
    for k in range(n):
        if k in (t, f):
            continue
        q = R.slot_xy(k, n, r)
        ub = R.unit(tip, q)
        ang = math.degrees(math.acos(max(-1, min(1, ua[0] * ub[0] + ua[1] * ub[1]))))
        if 30 <= ang <= 165:
            cands.append((abs(ang - 90), k, q, ub))
    for _, k, q, ub in sorted(cands):
        if kind == "centre":
            tailB, aimB = R.pose_centre(n, r, k, L)
            tipB = R.tip_of(tailB, aimB, L)
            if not clear_arrow(tailB, aimB, L, bx, n) or not R.path_clear(tipB, q, bx, k, R.BESIDE_CLEAR):
                continue
            return dict(t=t, t2=k, f=None, tailA=tailA, aimA=aimA, tailB=tailB, aimB=aimB, tipA=tip, tipB=tipB)
        tailB = (tip[0] - L * ub[0], tip[1] - L * ub[1])
        if not clear_arrow(tailB, q, L, bx, n) or not R.path_clear(tip, q, bx, k, R.BESIDE_CLEAR):
            continue
        return dict(t=t, t2=k, f=f, tailA=tailA, aimA=aimA, tailB=tailB, aimB=q, tipA=tip, tipB=tip)
    return None


def random_arrow(rng, names, obj_dir, tries=400):
    n, r, L = N8, RM, LMED
    bx = R.boxes(names, n, r, obj_dir)
    for _ in range(tries):
        rad = (r - 70) * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        tip = (R.C[0] + rad * math.cos(a), R.C[1] + rad * math.sin(a))
        th = rng.uniform(-math.pi, math.pi)
        u = (math.cos(th), math.sin(th))
        tail = (tip[0] - L * u[0], tip[1] - L * u[1])
        aim = (tip[0] + u[0], tip[1] + u[1])
        if not clear_arrow(tail, aim, L, bx, n):
            continue
        d = [math.dist(tip, R.slot_xy(k, n, r)) for k in range(n)]
        return dict(tail=tail, tip=tip, aim=aim, theta=th, hit=first_hit(tip, u, bx, n, margin=10),
                    nearest=int(np.argmin(d)), bx=bx)
    return None


# ----------------------------------------------------------------------------- token groups
def mask_positions(vlm, enc, mask):
    sx, sy = enc.scale
    rows, cols = enc.grid_hw
    m = vlm.merged_px
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return enc.image_pos[:0]
    rr = np.clip((ys * sy // m).astype(int), 0, rows - 1)
    cc = np.clip((xs * sx // m).astype(int), 0, cols - 1)
    idx = np.unique(rr * cols + cc)
    return enc.image_pos[idx]


def disc_mask(c, rad):
    yy, xx = np.mgrid[0:R.S, 0:R.S]
    return (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= rad * rad


def groups(vlm, enc, tail, aim, length, tip):
    am = R.arrow_mask(tail, aim, length) if tail is not None else np.zeros((R.S, R.S), bool)
    dm = disc_mask(tip, TIP_R) if tip is not None else np.zeros((R.S, R.S), bool)
    return {"shaft": mask_positions(vlm, enc, am & ~dm), "tip": mask_positions(vlm, enc, dm),
            "image": enc.image_pos, "text": vlm.text_positions(enc)}


def random_disc(rng, avoid, rad):
    for _ in range(500):
        c = (rng.uniform(rad, R.S - rad), rng.uniform(rad, R.S - rad))
        if all(math.dist(c, a) > 3 * rad for a in avoid):
            return c
    return (rad, rad)


# ----------------------------------------------------------------------------- scoring
def question(names, order):
    return R.QUESTION.format(opts="\n".join(f"{R.LETTERS[i]}) {names[s]}" for i, s in enumerate(order)))


class Scorer:
    def __init__(self, vlm):
        self.vlm = vlm
        self.ids = {L: vlm.answer_ids(L) for L in R.LETTERS}

    def logps(self, logits, order):
        import torch
        lp = torch.log_softmax(logits.float(), -1)
        return {s: float(torch.logsumexp(lp[self.ids[R.LETTERS[i]]], 0)) for i, s in enumerate(order)}


def orders(b, n, seed, k=2):
    o = list(range(n))
    random.Random(f"r14-{seed}-{b}").shuffle(o)
    return [o[i * n // k:] + o[:i * n // k] for i in range(k)]


# ----------------------------------------------------------------------------- ridge probes
def ridge_cv(X, Y, alphas=(1e0, 1e1, 1e2, 1e3, 1e4), folds=5, seed=0):
    """Dual-form ridge, standardised per fold. Returns best mean CV R2 over Y columns, and CV predictions."""
    n = len(X)
    idx = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(idx, folds)
    best = (-np.inf, None)
    for a in alphas:
        pred = np.zeros_like(Y, dtype=float)
        for p in parts:
            tr = np.setdiff1d(idx, p)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xt, Xv = (X[tr] - mu) / sd, (X[p] - mu) / sd
            ym = Y[tr].mean(0)
            K = Xt @ Xt.T
            coef = np.linalg.solve(K + a * np.eye(len(tr)), Y[tr] - ym)
            pred[p] = Xv @ (Xt.T @ coef) + ym
        r2 = np.mean([1 - ((Y[:, j] - pred[:, j]) ** 2).sum() / ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
                      for j in range(Y.shape[1])])
        if r2 > best[0]:
            best = (r2, pred, a)
    return float(best[0]), best[1], best[2]


def poly3(P):
    x, y = (P[:, 0] - R.S / 2) / R.S, (P[:, 1] - R.S / 2) / R.S
    cols = [x, y, x * x, y * y, x * y, x ** 3, y ** 3, x * x * y, x * y * y]
    return np.stack(cols, 1)


def ang_err(Y, P):
    a = np.arctan2(Y[:, 1], Y[:, 0])
    b = np.arctan2(P[:, 1], P[:, 0])
    return float(np.degrees(np.median(np.abs(np.angle(np.exp(1j * (a - b)))))))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["pairs", "probe", "patch", "knockout", "attn", "render"])
    ap.add_argument("--model", default="qwen3vl-8b")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--out", default="results_ring")
    ap.add_argument("--obj_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_bases", type=int, default=150, help="pairs/patch/knockout/attn: base scenes 0..n-1")
    ap.add_argument("--n_probe", type=int, default=800)
    ap.add_argument("--patch_layers", default="0,4,8,12,16,18,20,22,24,28,32")
    ap.add_argument("--ko_layers", default="12-23")
    ap.add_argument("--probe_save_layers", default="0,8,16,20,24,28,36")
    ap.add_argument("--render_dir", default="")
    args = ap.parse_args()
    pool = G.pool(args.obj_dir)
    od = os.path.join(args.out, args.model.replace("/", "_"), "ring_mech")
    os.makedirs(od, exist_ok=True)

    if args.stage == "render":   # CPU check: pair geometry and random arrows
        rd = args.render_dir or os.path.join(od, "render_check")
        os.makedirs(rd, exist_ok=True)
        stats = {}
        for kind in ("beside", "centre"):
            ok = 0
            for b in range(args.n_bases):
                names, side = R.base_scene(b, pool, args.seed)
                p = make_pair(b, names, side, kind, args.obj_dir)
                if p is None:
                    continue
                ok += 1
                if b < 4:
                    for w in "AB":
                        im, _ = render(names, N8, RM, p["tail" + w], p["aim" + w], LMED, args.obj_dir)
                        im.save(os.path.join(rd, f"pair_{kind}_b{b:03d}_{w}.png"))
            stats[kind] = f"{ok}/{args.n_bases}"
        rng = random.Random(args.seed)
        hits = 0
        for i in range(60):
            names, _ = R.base_scene(1000 + i, pool, args.seed)
            ra = random_arrow(rng, names, args.obj_dir)
            hits += ra is not None and ra["hit"] is not None
            if ra and i < 4:
                im, _ = render(names, N8, RM, ra["tail"], ra["aim"], LMED, args.obj_dir)
                im.save(os.path.join(rd, f"random_{i}.png"))
        stats["random_arrows_with_hit"] = f"{hits}/60"
        print(json.dumps(stats))
        return

    import torch
    from tqdm import tqdm
    from deixis.model import VLM
    vlm = VLM(args.model, device=args.device, dtype=args.dtype)
    sc = Scorer(vlm)
    res = {"args": vars(args)}
    out_path = os.path.join(od, f"{args.stage}.json")

    def enc_of(img, names, order):
        return vlm.encode(img, question(names, order))

    # ------------------------------------------------------------------ pairs + patch
    if args.stage in ("pairs", "patch"):
        layers = [int(x) for x in args.patch_layers.split(",")]
        rows = []
        for kind in ("beside", "centre"):
            for b in tqdm(range(args.n_bases), desc=f"{args.stage} {kind}"):
                names, side = R.base_scene(b, pool, args.seed)
                p = make_pair(b, names, side, kind, args.obj_dir)
                if p is None:
                    continue
                names8 = names[:N8]
                imA, bx = render(names, N8, RM, p["tailA"], p["aimA"], LMED, args.obj_dir)
                imB, _ = render(names, N8, RM, p["tailB"], p["aimB"], LMED, args.obj_dir)
                for oi, order in enumerate(orders(b, N8, args.seed, k=2 if args.stage == "pairs" else 1)):
                    eA, eB = enc_of(imA, names8, order), enc_of(imB, names8, order)
                    t, t2 = p["t"], p["t2"]
                    if args.stage == "pairs":
                        lA, lB = sc.logps(vlm.forward(eA), order), sc.logps(vlm.forward(eB), order)
                        rows.append({"kind": kind, "base": b, "order": oi, "t": t, "t2": t2, "f": p["f"],
                                     "logpA": lA, "logpB": lB,
                                     "pickA": max(lA, key=lA.get), "pickB": max(lB, key=lB.get)})
                        continue
                    # patch A -> B
                    _, actsA = vlm.run_cache(eA, positions=torch.arange(eA.seq_len), layers=layers)
                    lA, lB = sc.logps(vlm.forward(eA), order), sc.logps(vlm.forward(eB), order)
                    mA, mB = lA[t] - lA[t2], lB[t] - lB[t2]
                    gA = groups(vlm, eA, p["tailA"], p["aimA"], LMED, p["tipA"])
                    gB = groups(vlm, eB, p["tailB"], p["aimB"], LMED, p["tipB"])
                    G_ = {"shaft": torch.unique(torch.cat([gA["shaft"], gB["shaft"]])),
                          "tip": torch.unique(torch.cat([gA["tip"], gB["tip"]])),
                          "image": gB["image"], "text": gB["text"]}
                    assert eA.seq_len == eB.seq_len
                    pr = {}
                    for gname, pos in G_.items():
                        for li, L in enumerate(layers):
                            lp = sc.logps(vlm.forward(eB, patch={L: (pos, actsA[li, pos])}), order)
                            pr[f"{gname}@{L}"] = lp[t] - lp[t2]
                    rows.append({"kind": kind, "base": b, "t": t, "t2": t2, "f": p["f"], "mA": mA, "mB": mB,
                                 "patched": pr})
        res["rows"] = rows
        if args.stage == "pairs":
            summ = {}
            for kind in ("beside", "centre"):
                rs = [r for r in rows if r["kind"] == kind]
                if not rs:
                    continue
                sA = np.mean([r["pickA"] == r["t"] for r in rs])
                sB = np.mean([r["pickB"] == r["t2"] for r in rs])
                same = np.mean([r["pickA"] == r["pickB"] for r in rs])
                shift = np.mean([(r["logpA"][r["t"]] - r["logpB"][r["t"]]) + (r["logpB"][r["t2"]] - r["logpA"][r["t2"]])
                                 for r in rs])
                foil = np.mean([r["pickA"] == r["f"] and r["pickB"] == r["f"] for r in rs]) if kind == "beside" else None
                summ[kind] = {"n": len(rs), "acc_A_aims_t": round(float(sA), 4), "acc_B_aims_t2": round(float(sB), 4),
                              "same_answer_A_B": round(float(same), 4), "both_pick_foil": foil,
                              "direction_shift_logp": round(float(shift), 4)}
            res["summary"] = summ
        else:
            summ = {}
            for kind in ("beside", "centre"):
                rs = [r for r in rows if r["kind"] == kind and abs(r["mA"] - r["mB"]) > 1.0]
                summ[kind] = {"n_pairs_with_gap": len(rs),
                              "mean_gap_mA_minus_mB": round(float(np.mean([r["mA"] - r["mB"] for r in rs])), 4) if rs else None,
                              "restored": {k: round(float(np.median([(r["patched"][k] - r["mB"]) / (r["mA"] - r["mB"])
                                                                      for r in rs])), 4)
                                           for k in (rs[0]["patched"] if rs else {})}}
            res["summary"] = summ

    # ------------------------------------------------------------------ probe
    if args.stage == "probe":
        rng = random.Random(args.seed + 7)
        save_L = [int(x) for x in args.probe_save_layers.split(",")]
        nL = vlm.n_layers + 1
        feats = {g: [] for g in ("shaft", "tip", "last")}
        meta = []
        i = 0
        pbar = tqdm(total=args.n_probe, desc="probe")
        while len(meta) < args.n_probe:
            names, _ = R.base_scene(1000 + i, pool, args.seed)
            i += 1
            ra = random_arrow(rng, names, args.obj_dir)
            if ra is None:
                continue
            names8 = names[:N8]
            img, _ = render(names, N8, RM, ra["tail"], ra["aim"], LMED, args.obj_dir)
            order = orders(i, N8, args.seed, k=1)[0]
            enc = enc_of(img, names8, order)
            g = groups(vlm, enc, ra["tail"], ra["aim"], LMED, ra["tip"])
            pos = torch.cat([g["shaft"], g["tip"], torch.tensor([enc.last])])
            logits, acts = vlm.run_cache(enc, positions=pos)          # [nL, n_pos, d]
            ns, nt = len(g["shaft"]), len(g["tip"])
            feats["shaft"].append(acts[:, :ns].mean(1).half().numpy())
            feats["tip"].append(acts[:, ns:ns + nt].mean(1).half().numpy())
            feats["last"].append(acts[:, -1].half().numpy())
            lp = sc.logps(logits, order)
            meta.append({"theta": ra["theta"], "tip": ra["tip"], "hit": ra["hit"], "nearest": ra["nearest"],
                         "pick": max(lp, key=lp.get)})
            pbar.update(1)
        F = {k: np.stack(v) for k, v in feats.items()}   # [n, nL, d] float16; cast per layer
        np.savez_compressed(os.path.join(od, "probe_features.npz"),
                            **{f"{k}_L{L}": F[k][:, L].astype(np.float16) for k in F for L in save_L},
                            meta=json.dumps(meta))
        th = np.array([m["theta"] for m in meta])
        Yang = np.stack([np.cos(th), np.sin(th)], 1)
        P = np.array([m["tip"] for m in meta])
        r2_pos, _, _ = ridge_cv(poly3(P), Yang, alphas=(1e-3, 1e-2, 1e-1, 1, 10))
        out = {"control_tip_position_cubic_R2": round(r2_pos, 4), "angle": {}, "aimed_vs_nearest": {}}
        for gname in ("shaft", "tip", "last"):
            out["angle"][gname] = {}
            for L in range(nL):
                r2, pred, a = ridge_cv(F[gname][:, L].astype(np.float32), Yang)
                out["angle"][gname][L] = {"R2": round(r2, 4), "median_abs_err_deg": round(ang_err(Yang, pred), 1)}
        hit = np.array([m["hit"] is not None for m in meta])
        sl = lambda k: np.array([[math.cos(-math.pi / 2 + 2 * math.pi * k / N8), math.sin(-math.pi / 2 + 2 * math.pi * k / N8)]])
        Yaim = np.concatenate([sl(m["hit"]) for m in meta if m["hit"] is not None])
        Ynear = np.concatenate([sl(m["nearest"]) for m in meta if m["hit"] is not None])
        # aimed with nearest regressed out (what the aimed direction adds beyond the nearest object)
        B = np.linalg.lstsq(np.c_[Ynear, np.ones(len(Ynear))], Yaim, rcond=None)[0]
        Yres = Yaim - np.c_[Ynear, np.ones(len(Ynear))] @ B
        out["aimed_vs_nearest"]["n"] = int(hit.sum())
        out["aimed_vs_nearest"]["aimed_equals_nearest_rate"] = round(float(np.mean(
            [m["hit"] == m["nearest"] for m in meta if m["hit"] is not None])), 4)
        out["aimed_vs_nearest"]["model_picks_aimed"] = round(float(np.mean(
            [m["pick"] == m["hit"] for m in meta if m["hit"] is not None])), 4)
        out["aimed_vs_nearest"]["model_picks_nearest"] = round(float(np.mean(
            [m["pick"] == m["nearest"] for m in meta if m["hit"] is not None])), 4)
        out["aimed_vs_nearest"]["layers"] = {}
        for L in range(nL):
            X = F["last"][hit, L].astype(np.float32)
            out["aimed_vs_nearest"]["layers"][L] = {k: round(ridge_cv(X, Y)[0], 4)
                                                     for k, Y in (("aimed", Yaim), ("nearest", Ynear),
                                                                  ("aimed_given_nearest", Yres))}
        res.update(out)

    # ------------------------------------------------------------------ knockout
    if args.stage == "knockout":
        from b5_knockout import install_knockout
        st = install_knockout(vlm)
        k0, k1 = (int(x) for x in args.ko_layers.split("-"))
        conds = [c for c in R.conditions() if c[0] in ("n8_M_med_beside_nb", "n8_M_med_beside_far",
                                                        "n8_M_med_centre", "n8_M_med_online_d20")]
        rows = []
        for b in tqdm(range(args.n_bases), desc="knockout"):
            names, side = R.base_scene(b, pool, args.seed)
            for cid, _, cp in conds:
                img, m = R.build(b, names, side, cp, args.obj_dir)
                if img is None:
                    continue
                order = orders(b, N8, args.seed, k=1)[0]
                enc = enc_of(img, m["names"], order)
                tail, tip = m["tail"], m["tip"]
                aim = R.slot_xy(m["target_slot"], m["n"], m["radius"])
                g = groups(vlm, enc, tail, aim, m["length"], tip)
                rd = random_disc(random.Random(f"ko-{b}-{cid}"), [tip, *[R.slot_xy(k, 8, RM) for k in range(8)]], TIP_R)
                sets = {"none": None, "tip": g["tip"], "shaft": g["shaft"],
                        "random": mask_positions(vlm, enc, disc_mask(rd, TIP_R))}
                row = {"base": b, "cid": cid, "t": m["target_slot"], "nearest": m["tip_nearest_slot"], "res": {}}
                for sname, keys in sets.items():
                    if keys is None:
                        st.update(layers=set(), q=None, k=None)
                    else:
                        st.update(layers=set(range(k0, k1 + 1)), q=vlm.text_positions(enc), k=keys)
                    try:
                        lp = sc.logps(vlm.forward(enc), order)
                    finally:
                        st.update(layers=set(), q=None, k=None)
                    row["res"][sname] = {"pick": max(lp, key=lp.get), "logp_t": lp[m["target_slot"]],
                                         "logp_near": lp[m["tip_nearest_slot"]]}
                rows.append(row)
        summ = {}
        for cid in sorted({r["cid"] for r in rows}):
            rs = [r for r in rows if r["cid"] == cid]
            summ[cid] = {s: {"acc": round(float(np.mean([r["res"][s]["pick"] == r["t"] for r in rs])), 4),
                             "picks_nearest": round(float(np.mean([r["res"][s]["pick"] == r["nearest"] for r in rs])), 4),
                             "mean_dlogp_t_vs_none": round(float(np.mean([r["res"][s]["logp_t"] - r["res"]["none"]["logp_t"]
                                                                           for r in rs])), 4)}
                         for s in ("none", "tip", "shaft", "random")}
            summ[cid]["n"] = len(rs)
        res.update(rows=rows, summary=summ)

    # ------------------------------------------------------------------ attention
    if args.stage == "attn":
        lm = vlm.model.model.language_model
        lm.config._attn_implementation = "eager"
        conds = [c for c in R.conditions() if c[0] in ("n8_M_med_beside_nb", "n8_M_med_beside_far", "n8_M_med_centre")]
        acc = {}
        for b in tqdm(range(args.n_bases), desc="attn"):
            names, side = R.base_scene(b, pool, args.seed)
            for cid, _, cp in conds:
                img, m = R.build(b, names, side, cp, args.obj_dir)
                if img is None:
                    continue
                order = orders(b, N8, args.seed, k=1)[0]
                enc = enc_of(img, m["names"], order)
                aim = R.slot_xy(m["target_slot"], m["n"], m["radius"])
                g = groups(vlm, enc, m["tail"], aim, m["length"], m["tip"])
                bxs = R.boxes(names, m["n"], m["radius"], args.obj_dir)
                keyset = {"tip": g["tip"], "shaft": g["shaft"],
                          "target": vlm.image_tokens_in_box(enc, bxs[m["target_slot"]]),
                          "nearest": vlm.image_tokens_in_box(enc, bxs[m["tip_nearest_slot"]])}
                others = [vlm.image_tokens_in_box(enc, bxs[k]) for k in range(m["n"])
                          if k not in (m["target_slot"], m["tip_nearest_slot"])]
                keyset["other_objects_mean"] = None
                with torch.no_grad():
                    out = vlm.model(**enc.inputs, use_cache=False, output_attentions=True, logits_to_keep=1)
                tq = vlm.text_positions(enc).to(vlm.device)
                a = acc.setdefault(cid, {"n": 0})
                for L, att in enumerate(out.attentions):
                    A_last = att[0, :, enc.last].float()           # [H, s]
                    A_text = att[0, :, tq].float().mean(1)         # [H, s]
                    for qn, Aq in (("last", A_last), ("text", A_text)):
                        for kn, ks in keyset.items():
                            if kn == "other_objects_mean":
                                v = torch.stack([Aq[:, k.to(vlm.device)].sum(-1) for k in others]).mean(0)
                            else:
                                v = Aq[:, ks.to(vlm.device)].sum(-1)
                            key = f"{qn}|{kn}"
                            a.setdefault(key, np.zeros((len(out.attentions), Aq.shape[0])))
                            a[key][L] += v.cpu().numpy()
                a["n"] += 1
                del out
        summ = {}
        for cid, a in acc.items():
            n = a.pop("n")
            mean = {k: v / max(1, n) for k, v in a.items()}
            # top heads by attention from the last position to the tip and to the target
            top = {}
            for kn in ("tip", "shaft", "target", "nearest"):
                M = mean[f"last|{kn}"]
                flat = np.argsort(M.ravel())[::-1][:12]
                top[kn] = [(int(i // M.shape[1]), int(i % M.shape[1]), round(float(M.ravel()[i]), 4)) for i in flat]
            summ[cid] = {"n": n, "top_heads_last": top,
                         "layer_mean_last": {kn: [round(float(x), 4) for x in mean[f"last|{kn}"].mean(1)]
                                             for kn in ("tip", "shaft", "target", "nearest", "other_objects_mean")}}
            np.savez_compressed(os.path.join(od, f"attn_{cid}.npz"), **mean)
        res["summary"] = summ

    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res.get("summary", {k: v for k, v in res.items() if k not in ("rows", "args")}), indent=1,
                     default=str)[:6000])
    print("wrote", out_path)


if __name__ == "__main__":
    main()
