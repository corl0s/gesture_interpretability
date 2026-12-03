"""Build the 4-slide advisor deck on the BU 16:9 template (python-pptx). Output: paper/deck_2026-12-03/pointing_bu_2026-12-03.pptx"""
import copy
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPLATE = r"C:\Vishnu\Boston University\Thesis\BU_PowerPoint_template_16_9.pptx"
FIGS = os.path.join(ROOT, "paper", "figs")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pointing_bu_2026-12-03.pptx")

RED = RGBColor(0xCC, 0x00, 0x00)
INK = RGBColor(0x33, 0x33, 0x33)
BLACK = RGBColor(0, 0, 0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0xF2, 0xF2, 0xF2)
MID = RGBColor(0x80, 0x80, 0x80)
FONT = "Arial"

prs = Presentation(TEMPLATE)

# remove the template's example slides
sld_ids = prs.slides._sldIdLst
for sid in list(sld_ids):
    prs.part.drop_rel(sid.rId)
    sld_ids.remove(sid)

TITLE_ONLY = [l for l in prs.slide_layouts if l.name == "Title and Content"][0]


def new_slide(title):
    s = prs.slides.add_slide(TITLE_ONLY)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.35), Inches(0.45), Inches(9.3), Inches(0.55)
    t.text_frame.text = title
    tf = t.text_frame
    tf.word_wrap = True
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size = Pt(22)
            r.font.name = FONT
            r.font.color.rgb = BLACK
    return s


def text(s, x, y, w, h, paras, name=None):
    """paras: list of (text_or_runs, style) with style in {'head','body','bullet','small','num'}.
    text_or_runs may be a str or list of (str, bold)."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    tf.margin_top = tf.margin_bottom = Inches(0)
    first = True
    for content, style in paras:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        runs = [(content, False)] if isinstance(content, str) else content
        size, color, bold_all = {
            "head": (12, RED, True), "body": (10.5, INK, False), "bullet": (10.5, INK, False),
            "small": (9, MID, False), "big": (26, RED, True), "label": (9.5, INK, False),
        }[style]
        if style == "bullet":
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.17)))
            pPr.set("indent", str(-Inches(0.17)))
            bu = pPr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "\u2022"})
            pPr.append(bu)
        p.space_after = Pt(4 if style in ("bullet", "body") else 2)
        if style == "head":
            p.space_before = Pt(2)
        for txt, b in runs:
            r = p.add_run()
            r.text = txt
            r.font.size = Pt(size)
            r.font.name = FONT
            r.font.color.rgb = color
            r.font.bold = bold_all or b
    return tb


def card(s, x, y, w, h, num, head, body):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = GREY
    box.line.fill.background()
    box.shadow.inherit = False
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.12), Inches(y + 0.12), Inches(0.36), Inches(0.36))
    circ.fill.solid()
    circ.fill.fore_color.rgb = RED
    circ.line.fill.background()
    circ.shadow.inherit = False
    ctf = circ.text_frame
    ctf.margin_left = ctf.margin_right = ctf.margin_top = ctf.margin_bottom = 0
    ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
    cp = ctf.paragraphs[0]
    cp.alignment = PP_ALIGN.CENTER
    r = cp.add_run()
    r.text = str(num)
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(12), True, WHITE, FONT
    text(s, x + 0.6, y + 0.1, w - 0.72, h - 0.15, [(head, "head")] + [(b, "body") for b in body])


def table(s, x, y, w, rows, col_w, row_h=0.27, size=9.5, bold_rows=()):
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    for k in ("bandRow", "firstRow"):
        tblPr.set(k, "0")
    style = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # No Style, Table Grid -> we fill ourselves
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.025)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = BLACK if i == 0 else (GREY if i % 2 == 0 else WHITE)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = rows[i][j]
            r.font.size = Pt(size)
            r.font.name = FONT
            r.font.bold = i == 0 or i in bold_rows
            r.font.color.rgb = WHITE if i == 0 else INK
    return gt


def picture(s, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(os.path.join(FIGS, path), Inches(x), Inches(y), **kw)


# ---------------- Slide 1: why ----------------
s = new_slide("Why: VLMs pick the object nearest the fingertip")
text(s, 0.35, 1.2, 4.3, 3.6, [
    ("Why pointing", "head"),
    ("Pointing is the most basic way people refer to things. Robots, AR glasses and embodied assistants must "
     "resolve it, and current VLMs often get it wrong.", "body"),
    ("The failure (Qwen3-VL, controlled scenes)", "head"),
    ([("Same ray, only the fingertip moves. ", False), ("Tip beside a wrong object: accuracy .06\u2013.10", True),
      (" (chance .50).", False)], "bullet"),
    ("Holds for hand photos, cartoon hands and arrows; 2B to 32B (bigger is worse); Qwen2.5-VL too.", "bullet"),
    ("With all objects as options it picks the fingertip\u2019s neighbour 79% of the time.", "bullet"),
    ("Thesis question", "head"),
    ([("Why", True), (" does this happen inside the model, and can a mechanistic fix that ", False),
      ("transfers to real photos", True), (" repair it? Method: Kang et al. (2026), linear mechanisms in VLMs.", False)],
     "body"),
], name="Why text")
picture(s, "fig1_reach.png", 4.85, 1.25, w=4.85)
text(s, 4.85, 3.4, 4.85, 0.5, [
    ("Accuracy as the tip slides along a fixed ray toward the target; right: across model sizes.", "small"),
], name="Fig caption")
s.notes_slide.notes_text_frame.text = (
    "Problem first. Only the end point of the pointer changes; the ray always aims at the target. "
    "Near/touch is easy, but put the tip next to another object and the model picks that object. "
    "So the model's rule is proximity, not direction. This motivates looking inside.")

# ---------------- Slide 2: mechanism ----------------
s = new_slide("Inside: the model has the direction but reads out proximity")
card(s, 0.35, 1.2, 4.45, 1.0, 1, "Read-in, layers 12\u201323",
     ["Question tokens attend to the image around the fingertip (head 18:15). Blocking it fixes .29\u2013.42 of "
      "the error; a random region of the same size: 0."])
card(s, 0.35, 2.3, 4.45, 1.0, 2, "What is read",
     ["By L22\u201324 the fingertip tokens look like the nearest object (.94). The direction is still decodable "
      "from the hand (R\u00b2 .70\u2013.93) but unused."])
card(s, 0.35, 3.4, 4.45, 1.0, 3, "Readout, layers 17\u201325",
     ["Ten heads move it into the answer: .92 of the effect on new scenes, .87 on the arrow (random heads .04)."])
picture(s, "fig2_regionpatch.png", 5.0, 1.2, w=4.65)
text(s, 5.0, 3.2, 4.65, 1.4, [
    ("Region patching: the decision sits on fingertip and hand tokens, then moves to the answer text at L18\u201324. "
     "The pointed-at object\u2019s own tokens carry nothing.", "small"),
    ("A rank-1 fix", "head"),
    ([("A rank-1 LoReFT edit at L12\u201321 (frozen model) restores direction-following. On the never-trained "
       "arrow: ", False), (".05 \u2192 .93", True), (". A fixed steering vector cannot do this.", False)], "body"),
], name="Fix text")
s.notes_slide.notes_text_frame.text = (
    "Three stages. The model reads the fingertip region, the fingertip tokens carry what is nearest, and a small "
    "set of heads moves that into the answer. The direction is present but the readout ignores it. A tiny "
    "input-dependent edit makes the readout use it, and it generalises to a cue it never saw.")

# ---------------- Slide 3: real photos ----------------
s = new_slide("Real photos: the mechanism and the fix transfer")
text(s, 0.35, 1.15, 5.2, 0.3, [("Synthetic parts on untouched real photos, vs random controls", "head")])
table(s, 0.35, 1.5, 5.25, [
    ["Check", "Result", "Control"],
    ["Proximity bias (other vs target nearer)", ".50 vs .79", "CIs separate"],
    ["Head 18:15 attends to the fingertip", "10\u00d7", "random disc"],
    ["Blocking fingertip flips correct answers", "11%", "random 1%; words-only 0.4%"],
    ["Nudge fingertip toward target (L20)", "30 fixed vs 0", "random direction"],
    ["Pointing-selective heads (L19\u201324)", "3\u00d7 gesture vs words", "matched heads"],
    ["Same in Qwen2.5-VL-7B", "10% vs 0.5%", "random disc"],
], col_w=[2.55, 1.25, 1.45], row_h=0.36, size=9)
text(s, 0.35, 4.15, 5.25, 0.6, [
    ("590 train photos with one verified pointing hand (MediaPipe; ray hits the target); test split (283) agrees. "
     "\u201cNearer\u201d = other object closer to the fingertip.", "small"),
])

cd = CategoryChartData()
cd.categories = ["Other object nearer", "Target nearer"]
cd.add_series("Base model", (0.50, 0.79))
cd.add_series("+ rank-1 fix (synthetic-trained)", (0.73, 0.80))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5.85), Inches(1.15), Inches(3.8), Inches(3.0), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Accuracy on 590 new real photos"
tp = ch.chart_title.text_frame.paragraphs[0]
for r in tp.runs:
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(11), True, FONT, INK
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(9)
ch.legend.font.name = FONT
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 1.0, 0.0
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
va.tick_labels.font.size = Pt(9)
va.tick_labels.number_format = '0.0'
va.tick_labels.number_format_is_linked = False
va.format.line.fill.background()
ca = ch.category_axis
ca.tick_labels.font.size = Pt(9.5)
ca.tick_labels.font.name = FONT
plot = ch.plots[0]
plot.gap_width = 70
plot.overlap = -10
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = '.00'
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(10)
dl.font.bold = True
dl.font.name = FONT
for ser, col in zip(plot.series, (RGBColor(0x9E, 0x9E, 0x9E), RED)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
text(s, 5.85, 4.2, 2.4, 0.6, [
    ([("+23 points ", True), ("where the error happens (95% CI .66\u2013.80); no harm elsewhere.", False)], "label"),
])
s.notes_slide.notes_text_frame.text = (
    "This is the Kang-style transfer: we find components on synthetic pairs and apply them to untouched real photos. "
    "The bias is there, the fingertip read is there and is pointing-specific, nudging the fingertip changes the answer, "
    "and the fix trained only on synthetic scenes lifts accuracy from .50 to .73 exactly where another object is nearer "
    "the fingertip. Clean split: no people overlap with the fix's training hands. Replicated on the test split and in Qwen2.5-VL-7B.")

# ---------------- Slide 4: next ----------------
s = new_slide("Next: from one model family to a general account")
text(s, 0.35, 1.15, 4.5, 0.3, [("Plan to the ICML submission (late Jan 2027)", "head")])
card(s, 0.35, 1.5, 4.5, 0.78, 1, "Dec: a non-Qwen VLM", ["Gemma 3 or InternVL: behaviour, fingertip knockout, fix transfer."])
card(s, 0.35, 2.36, 4.5, 0.78, 2, "Dec: our own photographed pairs", ["Same scene, fingertip far vs near: true real-photo minimal pairs."])
card(s, 0.35, 3.22, 4.5, 0.78, 3, "Jan: tie the fix to the circuit", ["Which heads’ inputs the rank-1 edit changes; path patching in L19–24."])
card(s, 0.35, 4.08, 4.5, 0.78, 4, "Jan: side effects and writing", ["General-VQA check for the fix; paper draft to Harry."])
text(s, 5.15, 1.2, 4.5, 3.4, [
    ("What we cannot claim yet", "head"),
    ("Only Qwen models so far (Qwen3-VL 2B\u201332B, Qwen2.5-VL-7B).", "bullet"),
    ("Real-photo \u201cnearer\u201d is observational; boxes are noisy (checked 3 ways, same result).", "bullet"),
    ("The top-10 synthetic heads are general answer heads on real photos; only a group is pointing-selective.", "bullet"),
    ("The fix\u2019s hand cut-outs came from 8 test-split people; clean numbers use the train split.", "bullet"),
    ("Longer-term thesis", "head"),
    ("Gaze and other deictic cues; whether one readout circuit serves them all.", "body"),
    ("Questions for Harry", "head"),
    ("Is the real-photo transfer enough, or are photographed pairs needed? Which second model family?", "body"),
], name="Caveats text")
s.notes_slide.notes_text_frame.text = (
    "The biggest gap is a second model family. Then true real-photo minimal pairs. Then deepen the mechanism story "
    "by connecting the fix to the heads. Be upfront about the caveats.")

prs.save(OUT)
print("saved", OUT)
