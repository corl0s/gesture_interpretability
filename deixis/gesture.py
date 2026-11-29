"""Kang-style gesture scenes for gesture-ID extraction (Part B).

Canvas, grid and objects follow deixis/kang.py (896 x 896 black canvas, 4 x 4 cells of 224 px, Kang's
Objaverse renders), with two stated differences: objects are cropped to their visible outline and
resized so the longest side is OBJ_PX (Kang's PNGs are padded: the object spans ~48% of its tile), and
objects that are hard to see on black are excluded (POOL).

Design (targets x origins, one fixed scene):
  scene   = K objects at K distinct cells (same objects, cells and hand in every condition of the scene)
  target  = each of the K objects in turn (the hand points at its cell centre)
  origin  = the arm enters from one of ORIGINS (bottom, sides, top edges)
  cue     = photo (a real YouRefIt hand cut-out), cartoon (drawn hand), arrow, or empty (photo hand, no objects)
A (target, origin) combination is valid only if origin->target distance >= LEN + MIN_GAP and, for every
cue type, the drawn cue does not touch any object's box (dilated by MARGIN). All cue types share the
same valid set, so conditions are matched. Gesture IDs are then estimated as per-cell effects after
removing (scene, origin) means: Kang's "fix everything, vary one factor, subtract the mean", with the
origin averaged out so the ID is keyed by the pointed cell, not the arm angle.

Reach (b3_reach): by default the cue's base sits at the origin on the canvas edge and the fingertip stops at
least MIN_GAP short of the target ("far": the ray has to be extended). reach="near" / "touch" slides the same
cue, unchanged in size and direction, along the ray so the fingertip ends REACH_TIP px from the target's
centre (near: just outside a full-size object; touch: on the object). make_scene(reaches=...) keeps only
(target, origin) pairs that are clear in every listed reach, so the conditions are matched image for image.
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .stimuli import _unit, draw_arrow, draw_hand, draw_photo_hand

CANVAS, CELL, GRID = 896, 224, 4
OBJ_PX = 160
LEN = 340  # base -> fingertip length (px); 340 keeps ~30% of (target, origin) combos valid with 5 objects
MIN_GAP = 100  # origin->target distance must be >= LEN + MIN_GAP (fingertip stops short)
MARGIN = 8  # px dilation of object boxes for the overlap check
REACH_TIP = {"near": 100.0, "touch": 40.0}  # fingertip -> target centre (px); objects are <= OBJ_PX/2 = 80 half-size
CARTOON_K = 2.8
ARROW_COLOR = (200, 200, 200)
ORIGINS = {
    "bot_l": (150, 896), "bot_m": (448, 896), "bot_r": (746, 896),
    "left_hi": (0, 600), "left_lo": (0, 750), "right_hi": (896, 600), "right_lo": (896, 750),
    "top_l": (150, 0), "top_m": (448, 0), "top_r": (746, 0),
}
# Kang's 55 renders minus those hard to see on black (dark: lum < 60; spindly: alpha fill < 0.25; listed)
# and "glove" (a hand-shaped object, confusable with the pointing hand). 41 objects.
EXCLUDE = {"handsaw", "hook", "scissors", "tire", "camcorder", "cat", "chime", "monitor", "person", "handcuff",
           "axe", "clippers", "spoon", "glove"}
CUE_WORD = {"photo": "hand", "cartoon": "hand", "arrow": "arrow", "empty": "hand"}
QUERY = "Is the {cue} pointing at the {first} or the {second}?"
PREFIX = "The {cue} is pointing at the"


def pool(obj_dir: str) -> List[str]:
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(obj_dir) if f.endswith(".png"))
    return [n for n in names if n not in EXCLUDE]


def cell_center(c):
    return (c[0] * CELL + CELL / 2, c[1] * CELL + CELL / 2)


_obj_cache: Dict[Tuple[str, str], Image.Image] = {}


def trimmed(obj_dir: str, name: str) -> Image.Image:
    key = (obj_dir, name)
    if key not in _obj_cache:
        im = Image.open(os.path.join(obj_dir, f"{name}.png")).convert("RGBA")
        bb = im.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
        im = im.crop(bb)
        s = OBJ_PX / max(im.size)
        _obj_cache[key] = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return _obj_cache[key]


def obj_box(obj_dir: str, name: str, c):
    im = trimmed(obj_dir, name)
    cx, cy = cell_center(c)
    x0, y0 = int(cx - im.width / 2), int(cy - im.height / 2)
    return (x0, y0, x0 + im.width, y0 + im.height)


def draw_cue(layer: Image.Image, cue: str, origin, target, hand: str, hand_dir: str):
    if cue in ("photo", "empty"):
        draw_photo_hand(layer, origin, target, LEN, hand=hand, hand_dir=hand_dir)
    elif cue == "cartoon":
        draw_hand(layer, origin, target, LEN, CARTOON_K)
    elif cue == "arrow":
        draw_arrow(layer, origin, target, LEN, CARTOON_K, color=ARROW_COLOR)
    else:
        raise KeyError(cue)


def cue_mask(cue: str, origin, target, hand: str, hand_dir: str) -> np.ndarray:
    layer = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    draw_cue(layer, cue, origin, target, hand, hand_dir)
    return np.asarray(layer.getchannel("A")) > 20


@dataclass
class Scene:
    idx: int
    objects: List[Tuple[str, Tuple[int, int]]]  # (name, cell)
    hand: str
    valid: Dict[str, List[int]] = field(default_factory=dict)  # origin -> indices of valid targets


def cue_base(o, tc, reach: Optional[str] = None):
    """Where the cue's base goes: the origin (reach None, "far"), or slid along origin->target so the
    fingertip ends REACH_TIP[reach] px from the target centre."""
    if reach is None or reach == "far":
        return o
    ux, uy = _unit(o, tc)
    r = LEN + REACH_TIP[reach]
    return (tc[0] - ux * r, tc[1] - uy * r)


def make_scene(idx: int, names: List[str], hands: List[str], obj_dir: str, hand_dir: str, k: int = 5,
               seed: int = 0, cues=("photo", "cartoon", "arrow"), reaches=(None,)) -> Scene:
    rng = random.Random(f"{seed}-{idx}")
    cells = rng.sample([(x, y) for y in range(GRID) for x in range(GRID)], k)
    objs = list(zip(rng.sample(names, k), cells))
    sc = Scene(idx, objs, hands[idx % len(hands)])
    boxes = []
    for n, c in objs:
        x0, y0, x1, y1 = obj_box(obj_dir, n, c)
        boxes.append((max(0, x0 - MARGIN), max(0, y0 - MARGIN), min(CANVAS, x1 + MARGIN), min(CANVAS, y1 + MARGIN)))
    for oname, o in ORIGINS.items():
        ok = []
        for t, (_, c) in enumerate(objs):
            tc = cell_center(c)
            if math.dist(o, tc) < LEN + MIN_GAP:
                continue
            clear = True
            for reach in reaches:
                base = cue_base(o, tc, reach)
                # near/touch: the cue may reach the target's own box, never another object's
                chk = boxes if reach in (None, "far") else [b for j, b in enumerate(boxes) if j != t]
                for cue in cues:
                    m = cue_mask(cue, base, tc, sc.hand, hand_dir)
                    if any(m[y0:y1, x0:x1].any() for (x0, y0, x1, y1) in chk):
                        clear = False
                        break
                if not clear:
                    break
            if clear:
                ok.append(t)
        if len(ok) >= 2:  # need >= 2 targets per (scene, origin) to subtract a mean
            sc.valid[oname] = ok
    return sc


def foil_side_pose(sc: Scene, t: int, f: int, obj_dir: str, hand_dir: str, cues=("photo", "cartoon", "arrow"),
                   gap: float = 110.0, n_dir: int = 16):
    """Proximity-vs-direction control: the fingertip sits `gap` px from the FOIL's centre, but the cue points
    at the TARGET. Tries n_dir positions around the foil (fixed order) and returns (base, aim) for the first
    one where the cue touches no object box (dilated), the fingertip is nearest the foil, and the ray
    tip->target passes >= OBJ_PX/2 + MARGIN from the foil's centre; None if there is none."""
    tc, fc = cell_center(sc.objects[t][1]), cell_center(sc.objects[f][1])
    boxes = []
    for n, c in sc.objects:
        x0, y0, x1, y1 = obj_box(obj_dir, n, c)
        boxes.append((max(0, x0 - MARGIN), max(0, y0 - MARGIN), min(CANVAS, x1 + MARGIN), min(CANVAS, y1 + MARGIN)))
    clear_r = OBJ_PX / 2 + MARGIN
    for i in range(n_dir):
        a = 2 * math.pi * i / n_dir
        tip = (fc[0] + gap * math.cos(a), fc[1] + gap * math.sin(a))
        if not (0 <= tip[0] < CANVAS and 0 <= tip[1] < CANVAS):
            continue
        d = [math.dist(tip, cell_center(c)) for _, c in sc.objects]
        if int(np.argmin(d)) != f:
            continue
        ux, uy = _unit(tip, tc)
        # distance from the foil centre to the segment tip -> target
        L_ = math.dist(tip, tc)
        proj = max(0.0, min(L_, (fc[0] - tip[0]) * ux + (fc[1] - tip[1]) * uy))
        if math.dist(fc, (tip[0] + ux * proj, tip[1] + uy * proj)) < clear_r:
            continue
        base = (tip[0] - ux * LEN, tip[1] - uy * LEN)
        if all(not any(cue_mask(cue, base, tc, sc.hand, hand_dir)[y0:y1, x0:x1].any() for (x0, y0, x1, y1) in boxes)
               for cue in cues):
            return base, tc
    return None


def render(sc: Scene, origin: str, t: int, cue: str, obj_dir: str, hand_dir: str,
           reach: Optional[str] = None, pose=None, object_centers: Optional[Dict[int, Tuple[float, float]]] = None) -> Image.Image:
    img = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 255))
    if cue != "empty":
        for i, (n, c) in enumerate(sc.objects):
            im = trimmed(obj_dir, n)
            if object_centers and i in object_centers:
                cx, cy = object_centers[i]
                x0, y0 = int(cx - im.width / 2), int(cy - im.height / 2)
            else:
                x0, y0, _, _ = obj_box(obj_dir, n, c)
            img.paste(im, (x0, y0), im)
    layer = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    tc = cell_center(sc.objects[t][1])
    base, aim = pose if pose is not None else (cue_base(ORIGINS[origin], tc, reach), tc)
    draw_cue(layer, cue, base, aim, sc.hand, hand_dir)
    img.alpha_composite(layer)
    return img.convert("RGB")


def foil_index(sc: Scene, t: int, origin: str, rng: random.Random, ok_pair=None) -> int:
    """Foil = another object in the scene, preferring one at >= 25 deg from the target as seen from the
    origin (so the two-choice question has a clear answer); ok_pair(a, b) can veto token collisions."""
    o = ORIGINS[origin]
    tc = cell_center(sc.objects[t][1])
    cand = []
    for f, (n, c) in enumerate(sc.objects):
        if f == t or (ok_pair and not ok_pair(sc.objects[t][0], n)):
            continue
        a1 = math.degrees(math.atan2(tc[1] - o[1], tc[0] - o[0]))
        fc = cell_center(c)
        a2 = math.degrees(math.atan2(fc[1] - o[1], fc[0] - o[0]))
        d = abs(a1 - a2) % 360
        cand.append((min(d, 360 - d) >= 25, f))
    good = [f for g, f in cand if g] or [f for _, f in cand]
    return rng.choice(good)


def geometry(sc: Scene, origin: str, t: int, reach: Optional[str] = None) -> dict:
    tc = cell_center(sc.objects[t][1])
    o = cue_base(ORIGINS[origin], tc, reach)
    ux, uy = _unit(o, tc)
    tip = (o[0] + ux * LEN, o[1] + uy * LEN)
    d = [math.dist(tip, cell_center(c)) for _, c in sc.objects]
    return {"angle": math.degrees(math.atan2(-uy, ux)) % 360,  # 0 = right, 90 = up
            "tip": tip, "tip_gap": d[t], "tip_nearest": int(np.argmin(d))}
