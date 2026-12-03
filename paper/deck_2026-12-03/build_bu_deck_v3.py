"""Technical 3-slide deck (problem / what I do inside the model / what I found) on the BU 16:9 template.
Uses the real stimuli exported by experiments/r12_deck_images.py (put them in paper/deck_2026-12-03/imgs/);
missing images are drawn as labelled grey slots. Output: paper/deck_2026-12-03/pointing_technical_bu.pptx"""
import os

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TEMPLATE = r"C:\Vishnu\Boston University\Thesis\BU_PowerPoint_template_16_9.pptx"
IMGS = os.path.join(HERE, "imgs")
FIGS = os.path.join(ROOT, "paper", "figs")
OUT = os.path.join(HERE, "pointing_technical_bu.pptx")

RED = RGBColor(0xCC, 0x00, 0x00)
INK = RGBColor(0x33, 0x33, 0x33)
BLACK = RGBColor(0, 0, 0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0xF2, 0xF2, 0xF2)
MID = RGBColor(0x80, 0x80, 0x80)
LIGHT = RGBColor(0xBF, 0xBF, 0xBF)
FONT = "Arial"

prs = Presentation(TEMPLATE)
ids = prs.slides._sldIdLst
for sid in list(ids):
    prs.part.drop_rel(sid.rId)
    ids.remove(sid)
LAYOUT = [l for l in prs.slide_layouts if l.name == "Title and Content"][0]
MISSING = []


def new_slide(title, notes):
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.35), Inches(0.42), Inches(9.3), Inches(0.6)
    t.text_frame.text = title
    t.text_frame.word_wrap = True
    for r in t.text_frame.paragraphs[0].runs:
        r.font.size, r.font.name, r.font.color.rgb = Pt(20), FONT, BLACK
    s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, x, y, w, h, paras, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, (runs, size, color, bold) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(3)
        for txt, b in ([(runs, False)] if isinstance(runs, str) else runs):
            r = p.add_run()
            r.text = txt
            r.font.size, r.font.name, r.font.color.rgb = Pt(size), FONT, color
            r.font.bold = bold or b
    return tb


def box(s, kind, x, y, w, h, fill, line=None, radius=None):
    sh = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None:
        sh.adjustments[0] = radius
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1.25)
    sh.shadow.inherit = False
    return sh


def arrow(s, x1, y1, x2, y2, color=INK, width=2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


def image(s, name, x, y, w, h, folder=IMGS):
    """Fit the image inside (w, h) keeping its aspect ratio, centred; a labelled slot if it is missing."""
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        MISSING.append(name)
        sl = box(s, MSO_SHAPE.RECTANGLE, x, y, w, h, GREY, line=LIGHT)
        tf = sl.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = f"[{name}]"
        r.font.size, r.font.name, r.font.color.rgb = Pt(9), FONT, MID
        return sl
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    dw, dh = iw * sc, ih * sc
    return s.shapes.add_picture(path, Inches(x + (w - dw) / 2), Inches(y + (h - dh) / 2), Inches(dw), Inches(dh))


def num(s, x, y, n, d=0.3):
    c = box(s, MSO_SHAPE.OVAL, x, y, d, d, RED)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(11), True, FONT, WHITE


# ======================= 1. Problem =======================
s = new_slide(
    "Problem: VLMs resolve pointing by fingertip proximity, not by direction",
    "Stimuli follow Kang et al.: Objaverse objects on a black 896x896 canvas, a real YouRefIt hand cut-out (or a cartoon "
    "hand / arrow) that always points at the target. Only the fingertip position changes along the same ray. "
    "Two-choice question 'Is the hand pointing at the X or the Y?', scored by the log-prob difference of the two names, "
    "both orders. Qwen3-VL-8B: far .58, near .85, touch .97; tip beside the other object .10 (photo), .05 cartoon, .06 arrow. "
    "Scale makes it worse: foil_side .08 (2B) to .03 (32B). Qwen2.5-VL-7B .20. With all objects as options, 79% of answers "
    "pick the object nearest the fingertip. Real YouRefIt photos (590 frames with one verified pointing hand): .50 when "
    "another object is nearer the fingertip vs .79 when the target is nearest.")
W, Y = 1.62, 1.2
cols = [
    ("syn_far.png", "tip far from all objects", ".58"),
    ("syn_touch.png", "tip touches the target", ".97"),
    ("syn_foil.png", "tip beside another object", ".10"),
    ("syn_arrow_foil.png", "same, arrow cue", ".06"),
]
for k, (img, cap, acc) in enumerate(cols):
    x = 0.35 + k * (W + 0.12)
    image(s, img, x, Y, W, W)
    text(s, x, Y + W + 0.06, W, 0.5, [(cap, 9, INK, False), ([(acc, True), (" accuracy", False)], 12,
                                                            RED if k >= 2 else INK, False)])
image(s, "real_wrong_0.png", 7.35, Y, 2.3, W)
text(s, 7.35, Y + W + 0.06, 2.3, 0.5, [("real photo (YouRefIt), other object nearer", 9, INK, False),
                                        ([(".50", True), (" vs .79 when target nearest", False)], 12, RED, False)])
text(s, 0.35, 3.5, 3.6, 0.3, [("Qwen3-VL-8B, two-choice, chance = .50", 9, MID, False)])
stats = [
    (".08 \u2192 .03", "2B \u2192 32B: scaling makes it worse"),
    ("79%", "of n-way answers pick the fingertip\u2019s neighbour"),
    (".20", "Qwen2.5-VL-7B, tip beside other object"),
]
for k, (big, small) in enumerate(stats):
    x = 0.35 + k * 2.35
    box(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 3.82, 2.2, 0.85, GREY, radius=0.12)
    text(s, x + 0.12, 3.88, 1.96, 0.8, [(big, 18, RED, True), (small, 9, INK, False)])
text(s, 7.35, 3.85, 2.3, 0.8, [
    ([("Question: ", True), ("where inside the model does proximity beat direction, and can that be fixed?", False)],
     10, INK, False)])

# ======================= 2. What I do inside the model =======================
s = new_slide(
    "Method: causal interventions, then transfer to real photos",
    "Model: Qwen3-VL-8B, 36 decoder layers, 32 heads each. Step 1 on synthetic minimal pairs (only the fingertip moves): "
    "region/activation patching between the two images tells where the difference is carried; head patching tells which "
    "heads move it; attention knockout from text to image regions tells which image area is read; linear probes tell what "
    "the fingertip and hand tokens encode (direction vs nearest object, with a position-only control); steering and a "
    "rank-1 LoReFT edit test causality and repair. Step 2 (Kang-style transfer): apply the same components, unchanged, to "
    "untouched YouRefIt photos (MediaPipe fingertip; one verified pointing hand), each against a matched random control: "
    "random heads from the same layers, a same-size random disc, a same-norm random direction, and a words-only question.")
image(s, "syn_regions.png", 0.35, 1.2, 2.5, 2.5)
text(s, 0.35, 3.75, 2.5, 0.35, [("Regions on a minimal pair: fingertip, hand, target, other", 9, MID, False)])
image(s, "real_right_0.png", 0.35, 4.1, 1.25, 0.85)
text(s, 1.68, 4.12, 1.2, 0.85, [("Real photo: fingertip disc (cyan) vs same-size random disc", 8, MID, False)])
tiles = [
    ("Region patching", "Copy a region\u2019s activations from one image of the pair into the other, per layer.",
     "where is the decision?", "random region"),
    ("Head patching", "Same, one attention head at a time; then the top heads jointly, on held-out scenes.",
     "which heads move it?", "random heads, same layers"),
    ("Attention knockout", "Block text tokens from attending to the fingertip disc in chosen layers.",
     "is the fingertip read used?", "same-size random disc"),
    ("Linear probes", "Decode pointing direction and \u201cwhich object\u201d from fingertip / hand tokens per layer.",
     "what is stored there?", "fingertip position only"),
    ("Steering", "Add (target \u2212 other) residual to the fingertip tokens at one layer.",
     "does it cause the answer?", "same-norm random direction"),
    ("Rank-1 LoReFT", "Learn one-direction edit at L12\u201321 (frozen model) on synthetic scenes only.",
     "can the readout be repaired?", "fixed steering vector"),
]
TX, TW, TH = 3.05, 2.13, 1.62
for k, (name, how, q, ctrl) in enumerate(tiles):
    cx = TX + (k % 3) * (TW + 0.1)
    cy = 1.15 + (k // 3) * (TH + 0.08)
    box(s, MSO_SHAPE.ROUNDED_RECTANGLE, cx, cy, TW, TH, GREY, radius=0.07)
    num(s, cx + 0.1, cy + 0.1, k + 1)
    text(s, cx + 0.48, cy + 0.12, TW - 0.55, 0.3, [(name, 11, RED, True)])
    text(s, cx + 0.12, cy + 0.48, TW - 0.22, TH - 0.5, [
        ([("Q: ", True), (q, False)], 9, BLACK, False),
        (how, 9, INK, False),
        ([("Control: ", True), (ctrl, False)], 8.5, MID, False),
    ])
text(s, TX, 4.55, 5.2, 0.4, [([("Then: ", True), ("the same components, unchanged, on 873 untouched real photos "
                                                  "(Kang-style transfer), plus a words-only question as a specificity control.",
                                                  False)], 9.5, INK, False)])

# ======================= 3. What I found =======================
s = new_slide(
    "Finding: the direction is present, but the readout uses the fingertip",
    "Circuit on synthetic scenes: (1) read-in at L12-23: question tokens attend to the fingertip (head 18:15); blocking a "
    "16-token fingertip disc fixes .29 of the error, a 42-token disc .42, a random disc 0. (2) By L22-24 the fingertip "
    "token is most similar to the nearest object (.94, chance .20) while the pointing direction stays decodable from hand "
    "tokens (R2 .70-.93 vs .46 from position alone). (3) Ten heads in L17-25 move this into the answer prefix: .92 restored on "
    "held-out scenes, .87 on the arrow, random heads .04. Region patching shows the hand-off from fingertip/hand tokens to "
    "the answer text at L18-24; the objects' own tokens carry nothing. Real photos: fingertip knockout flips 11% of correct "
    "answers (random 1%, words-only 0.4%); steering at L20 30 fixed vs 0; the rank-1 edit trained only on synthetic scenes: "
    ".50 -> .73 [.66, .80] on 590 clean train photos, target-nearer unchanged. It works by keeping the direction decodable "
    "late (L26 R2 .47 vs .20). Caveats: Qwen only; top-10 heads are general answer heads on real photos (a held-out group "
    "of 8 at L19-24 is pointing-selective).")
stages = [
    ("Read-in  L12\u201323", "text attends to the fingertip (head 18:15)", "knockout fixes .29\u2013.42; random 0"),
    ("Fingertip tokens  by L24", "look like the nearest object (.94)", "direction decodable (R\u00b2 .70\u2013.93) but unused"),
    ("Readout  L17\u201325", "10 heads write it into the answer", ".92 held-out, .87 arrow; random .04"),
]
SW = 2.85
for k, (h, a, b) in enumerate(stages):
    x = 0.35 + k * (SW + 0.37)
    box(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.15, SW, 0.95, RED if k != 1 else BLACK, radius=0.12)
    text(s, x + 0.12, 1.2, SW - 0.24, 0.9, [(h, 11, WHITE, True), (a, 9.5, WHITE, False), (b, 8.5, WHITE, False)])
    if k < 2:
        arrow(s, x + SW + 0.04, 1.62, x + SW + 0.33, 1.62)
image(s, "fig2_regionpatch.png", 0.35, 2.25, 3.55, 1.55, folder=FIGS)
text(s, 0.35, 3.82, 3.55, 0.6, [("Region patching (209 pairs): decision on fingertip/hand tokens, handed to the answer "
                                 "text at L18\u201324; objects\u2019 own tokens \u2248 0.", 8.5, MID, False)])
image(s, "real_wrong_1.png", 4.05, 2.25, 2.4, 1.8)
text(s, 4.05, 4.08, 2.4, 0.6, [("Real photo: base answers the nearer object; with the rank-1 fix, the target.", 8.5, MID,
                                False)])
cd = CategoryChartData()
cd.categories = ["Other nearer", "Target nearer"]
cd.add_series("Base", (0.50, 0.79))
cd.add_series("Rank-1 fix", (0.73, 0.80))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.6), Inches(2.2), Inches(3.05), Inches(2.45), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "590 real photos (clean split)"
for r in ch.chart_title.text_frame.paragraphs[0].runs:
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(10), True, FONT, INK
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size, ch.legend.font.name = Pt(8.5), FONT
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 1.0, 0.0
va.visible = False
va.has_major_gridlines = False
ca = ch.category_axis
ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(9), FONT
ca.format.line.color.rgb = LIGHT
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, -10
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format, dl.number_format_is_linked = '.00', False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.bold, dl.font.name = Pt(10), True, FONT
for ser, col in zip(plot.series, (LIGHT, RED)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
text(s, 0.35, 4.3, 3.55, 0.5, [([("Real photos also: ", True), ("fingertip knockout flips 11% of correct answers (random 1%, "
                                 "words-only 0.4%); steering 30 fixed vs 0. Same in Qwen2.5-VL-7B.", False)], 9, INK, False)])

prs.save(OUT)
print("saved", OUT)
print("missing images:", sorted(set(MISSING)) or "none")
