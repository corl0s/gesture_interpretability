"""Illustrations of the planned systematic ring study (Harry, 2026-12-03).

Objects are cropped from our own synthetic stimuli (Kang renders) in paper/deck_2026-12-03/imgs; no model is run.
Writes ring_variations.png (all panels) next to this script.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
IMGS = os.path.join(HERE, "..", "deck_2026-12-03", "imgs")
CROPS = [  # (file, box, name); boxes inset inside the drawn annotation boxes
    ("syn_scene311/syn_far.png", (262, 40, 412, 186), "bell"),
    ("syn_scene311/syn_far.png", (486, 72, 636, 154), "bicycle"),
    ("syn_scene311/syn_far.png", (28, 505, 196, 615), "fish"),
    ("syn_scene311/syn_far.png", (478, 700, 642, 864), "camel"),
    ("syn_scene306/syn_far.png", (270, 252, 404, 416), "fan"),
    ("syn_scene306/syn_far.png", (476, 256, 642, 414), "bird"),
    ("syn_scene311/syn_far.png", (33, 700, 192, 866), "bread"),
    ("syn_far.png", (710, 727, 860, 842), "Bible"),
    ("syn_far.png", (28, 486, 196, 634), "valve"),
    ("syn_scene306/syn_far.png", (555, 709, 568, 860), "pen"),
]
S, R, OBJ = 520, 195, 74
GREEN, RED, WHITE, GREY = (60, 200, 90), (235, 60, 60), (255, 255, 255), (120, 120, 120)


def font(n, bold=False):
    for f in (("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def load_objects():
    out = []
    for f, box, name in CROPS:
        im = Image.open(os.path.join(IMGS, f)).convert("RGB").crop(box)
        a = np.asarray(im).astype(int)
        alpha = ((a.max(axis=2) > 18) * 255).astype(np.uint8)
        rgba = im.convert("RGBA")
        rgba.putalpha(Image.fromarray(alpha))
        rgba.thumbnail((OBJ, OBJ))
        out.append((rgba, name))
    return out


RAD = [R]


def pos(k, n):
    a = -math.pi / 2 + 2 * math.pi * k / n
    return (S / 2 + RAD[0] * math.cos(a), S / 2 + RAD[0] * math.sin(a))


def with_radius(r, fn):
    RAD[0] = r
    try:
        return fn()
    finally:
        RAD[0] = R


def arrow(d, tail, tip, color=WHITE, w=7):
    d.line((tail, tip), fill=color, width=w)
    ux, uy = tip[0] - tail[0], tip[1] - tail[1]
    L = math.hypot(ux, uy)
    ux, uy = ux / L, uy / L
    h = 22
    p1 = (tip[0] - h * ux + 0.6 * h * uy, tip[1] - h * uy - 0.6 * h * ux)
    p2 = (tip[0] - h * ux - 0.6 * h * uy, tip[1] - h * uy + 0.6 * h * ux)
    d.polygon((tip, p1, p2), fill=color)


def dashed(d, a, b, color=GREY, seg=10):
    L = math.dist(a, b)
    n = int(L // seg)
    for i in range(0, n, 2):
        t0, t1 = i / n, min(1, (i + 1) / n)
        d.line(((a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)), fill=color, width=2)


def scene(objs, n, target, tail=None, tip=None, foil=None, gap_aim=None):
    im = Image.new("RGB", (S, S), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for k in range(n):
        o, _ = objs[k % len(objs)]
        x, y = pos(k, n)
        im.paste(o, (int(x - o.width / 2), int(y - o.height / 2)), o)
        if k == target:
            d.ellipse((x - 48, y - 48, x + 48, y + 48), outline=GREEN, width=4)
        if foil is not None and k == foil:
            d.ellipse((x - 48, y - 48, x + 48, y + 48), outline=RED, width=4)
    if tip is not None:
        aim = gap_aim if gap_aim else pos(target, n)
        dashed(d, tip, aim)
        arrow(d, tail, tip)
    return im


def along(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def unit(p, q):
    L = math.dist(p, q)
    return ((q[0] - p[0]) / L, (q[1] - p[1]) / L)


def on_line(n, target, frac_left, L=110):
    """Arrow on the centre->target line; tip at distance frac_left*R from the target."""
    c, t = (S / 2, S / 2), pos(target, n)
    tip = along(t, c, frac_left)
    u = unit(c, t)
    return (tip[0] - L * u[0], tip[1] - L * u[1]), tip


def centre(n, target, L=110):
    c, t = (S / 2, S / 2), pos(target, n)
    u = unit(c, t)
    return (c[0] - 0.35 * L * u[0], c[1] - 0.35 * L * u[1]), (c[0] + 0.65 * L * u[0], c[1] + 0.65 * L * u[1])


def beside(n, target, foil, L=110, inward=0.72):
    """Tip next to the foil, arrow still aimed at the target."""
    f = pos(foil, n)
    tip = along((S / 2, S / 2), f, inward)
    u = unit(tip, pos(target, n))
    return (tip[0] - L * u[0], tip[1] - L * u[1]), tip


def main():
    objs = load_objects()
    T = 1  # bicycle
    rows = [
        ("A. Where the arrow sits", [
            ("Centre: all objects equally far", scene(objs, 8, T, *centre(8, T))),
            ("On the line, tip near the target", scene(objs, 8, T, *on_line(8, T, 0.3))),
            ("Tip beside the neighbour (bell)", scene(objs, 8, T, *beside(8, T, 0, L=75), foil=0)),
            ("Tip beside a far object (bread)", scene(objs, 8, T, *beside(8, T, 6, L=110, inward=0.62), foil=6)),
        ]),
        ("B. Distance from arrow tip to target (on the line)", [
            ("75% of the radius away", scene(objs, 8, T, *on_line(8, T, 0.80))),
            ("50% away", scene(objs, 8, T, *on_line(8, T, 0.55))),
            ("25% away", scene(objs, 8, T, *on_line(8, T, 0.30))),
            ("Touching", scene(objs, 8, T, *on_line(8, T, 0.13))),
        ]),
        ("C. Number of objects / arrow length", [
            ("8 objects (45° apart)", scene(objs, 8, T, *centre(8, T))),
            ("10 objects (36° apart)", scene(objs, 10, T, *centre(10, T))),
            ("Short arrow", scene(objs, 8, T, *centre(8, T, L=60))),
            ("Long arrow", scene(objs, 8, T, *centre(8, T, L=170))),
        ]),
    ]
    rows.append(("E. Circle size (same arrow, same objects)", [
        ("Small circle", with_radius(110, lambda: scene(objs, 8, T, *centre(8, T)))),
        ("Medium circle", with_radius(160, lambda: scene(objs, 8, T, *centre(8, T)))),
        ("Big circle", with_radius(212, lambda: scene(objs, 8, T, *centre(8, T)))),
        ("Big circle, tip beside the bell", with_radius(212, lambda: scene(objs, 8, T, *beside(8, T, 0, L=75), foil=0))),
    ]))
    # controls
    gap = along(pos(1, 8), pos(2, 8), 0.5)
    c = (S / 2, S / 2)
    u = unit(c, gap)
    rows.append(("D. Controls", [
        ("No arrow (guessing bias)", scene(objs, 8, T)),
        ("Arrow points between two objects", scene(objs, 8, -1, (c[0] - 38 * u[0], c[1] - 38 * u[1]),
                                                    (c[0] + 72 * u[0], c[1] + 72 * u[1]), gap_aim=gap)),
        ("Other target (camel)", scene(objs, 8, 3, *centre(8, 3))),
        ("Other target, tip beside fan", scene(objs, 8, 3, *beside(8, 3, 4, L=70), foil=4)),
    ]))
    pad, cap, head = 16, 46, 54
    W = 4 * S + 5 * pad
    H = 90 + len(rows) * (head + S + cap) + 120
    fig = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(fig)
    d.text((pad, 20), "Planned ring study: arrow + objects on a circle (one parameter changed per row)",
           fill=(30, 30, 30), font=font(40, True))
    y = 90
    for title, panels in rows:
        d.text((pad, y + 8), title, fill=(200, 16, 46), font=font(34, True))
        y += head
        for i, (lab, im) in enumerate(panels):
            x = pad + i * (S + pad)
            fig.paste(im, (x, y))
            d.text((x + 4, y + S + 8), lab, fill=(30, 30, 30), font=font(26))
        y += S + cap
    d.text((pad, y + 10), "Green circle = pointed-at object (target).  Red circle = the object next to the arrow tip.  "
           "Grey dashes = the arrow's direction.", fill=(60, 60, 60), font=font(26))
    d.text((pad, y + 50), "Questions: 2-way “Is the arrow pointing at the bicycle or the bell?”   "
           "N-way “Which object is the arrow pointing at? (bell, bicycle, fish, …)”",
           fill=(60, 60, 60), font=font(26))
    out = os.path.join(HERE, "ring_variations.png")
    fig.save(out)
    print(out, fig.size)


if __name__ == "__main__":
    main()
