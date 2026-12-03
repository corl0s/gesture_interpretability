"""Intro deck for an advisor new to the topic: 4 slides, two main ideas, on the BU 16:9 template.
Output: paper/deck_2026-12-03/pointing_intro_bu.pptx"""
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

TEMPLATE = r"C:\Vishnu\Boston University\Thesis\BU_PowerPoint_template_16_9.pptx"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pointing_intro_bu.pptx")

RED = RGBColor(0xCC, 0x00, 0x00)
INK = RGBColor(0x33, 0x33, 0x33)
BLACK = RGBColor(0, 0, 0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0xF2, 0xF2, 0xF2)
MID = RGBColor(0x8A, 0x8A, 0x8A)
LIGHT = RGBColor(0xBF, 0xBF, 0xBF)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
SKIN = RGBColor(0xE0, 0xA8, 0x7E)
SLEEVE = RGBColor(0x3D, 0x4F, 0x7A)
FONT = "Arial"

prs = Presentation(TEMPLATE)
ids = prs.slides._sldIdLst
for sid in list(ids):
    prs.part.drop_rel(sid.rId)
    ids.remove(sid)
LAYOUT = [l for l in prs.slide_layouts if l.name == "Title and Content"][0]


def new_slide(title, notes):
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.35), Inches(0.45), Inches(9.3), Inches(0.6)
    t.text_frame.text = title
    for r in t.text_frame.paragraphs[0].runs:
        r.font.size, r.font.name, r.font.color.rgb = Pt(24), FONT, BLACK
    s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, x, y, w, h, paras, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """paras: list of (runs, size, color, bold) where runs is str or list of (str, bold)."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, (runs, size, color, bold) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6)
        for txt, b in ([(runs, False)] if isinstance(runs, str) else runs):
            r = p.add_run()
            r.text = txt
            r.font.size, r.font.name, r.font.color.rgb = Pt(size), FONT, color
            r.font.bold = bold or b
    return tb


def shape(s, kind, x, y, w, h, fill, line=None, txt=None, size=12, color=WHITE, bold=True, radius=None):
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
        sh.line.width = Pt(1.5)
    sh.shadow.inherit = False
    if txt is not None:
        tf = sh.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.08)
        tf.margin_top = tf.margin_bottom = Inches(0.04)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        lines = txt if isinstance(txt, list) else [txt]
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            runs = [(ln, bold)] if isinstance(ln, str) else ln
            for t_, b in runs:
                r = p.add_run()
                r.text = t_
                r.font.size, r.font.name, r.font.color.rgb, r.font.bold = Pt(size), FONT, color, b
    return sh


def line(s, x1, y1, x2, y2, color, width, dash=False, arrow=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        d = ln.makeelement(qn("a:prstDash"), {"val": "dash"})
        ln.append(d)
    if arrow:
        tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
        ln.append(tail)
    return c


def scene(s, ox, oy, answer=True):
    """Schematic: an arm pointing at a cup, with its fingertip right next to a ball. Origin = top-left of a 4.4 x 3.3 box."""
    # arm + hand + finger
    line(s, ox + 0.3, oy + 3.1, ox + 1.25, oy + 2.15, SLEEVE, 14)
    shape(s, MSO_SHAPE.OVAL, ox + 1.07, oy + 1.92, 0.42, 0.42, SKIN)
    line(s, ox + 1.4, oy + 2.0, ox + 1.72, oy + 1.72, SKIN, 7)
    tip = (ox + 1.74, oy + 1.7)
    # ray along the finger to the cup
    line(s, tip[0], tip[1], ox + 3.55, oy + 0.42, MID, 1.5, dash=True, arrow=True)
    # cup (pointed at), far along the ray
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, ox + 3.55, oy + 0.1, 0.62, 0.55, GREEN, txt="cup", size=11, radius=0.2)
    text(s, ox + 2.4, oy + 0.28, 1.1, 0.3, [("pointed at", 10, GREEN, True)], align=PP_ALIGN.RIGHT)
    # ball, right beside the fingertip
    shape(s, MSO_SHAPE.OVAL, ox + 1.92, oy + 1.52, 0.62, 0.62, RED, txt="ball", size=11)
    text(s, ox + 2.62, oy + 1.72, 1.8, 0.5, [("nearest the fingertip", 10, RED, True)])
    if answer:
        shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, ox + 2.0, oy + 2.45, 1.9, 0.5, GREY,
              txt=[[("AI: ", True), ("\u201cthe ball\u201d", False)]], size=12, color=INK, radius=0.25)


# ---------------- 1. The problem ----------------
s = new_slide(
    "Can an AI model tell what you are pointing at?",
    "Introduce the problem. Pointing is the most basic way people refer to things, and assistants, robots and AR "
    "glasses will need it. Vision-language models are AI models that look at an image and answer questions about it "
    "(like ChatGPT with images). Ask one 'what is the person pointing at?' and it often fails. In our controlled tests "
    "the finger points at the cup, but the fingertip happens to end next to the ball, and the model says 'the ball'. "
    "With the tip next to a wrong object it is right only 6 to 10 percent of the time (a coin flip would be 50). "
    "Bigger models (2B to 32B) are not better. My thesis asks why, by opening up the model: "
    "mechanistic interpretability means finding which internal parts cause an answer, and testing it by changing them.")
text(s, 0.35, 1.35, 4.4, 3.4, [
    ("Pointing is how people refer to things. Assistants, robots and AR glasses will need to understand it.", 14, INK, False),
    ("Vision-language models (AI that answers questions about images) often get it wrong.", 14, INK, False),
    ([("My thesis: ", True), ("open the model up, find ", False), ("why", True), (" it fails, and fix it.", False)], 14, INK, False),
])
scene(s, 5.1, 1.35)
text(s, 0.35, 3.85, 4.4, 0.9, [
    ([("6\u201310%", True)], 32, RED, True),
    ("correct when the fingertip ends beside a wrong object (a coin flip gets 50%)", 11, MID, False),
])

# ---------------- 2. Main idea 1 ----------------
s = new_slide(
    "The model answers with whatever is at the fingertip",
    "This is the first main finding. Inside the model, the question words look at the small area of the image around "
    "the fingertip, and the model answers with the object it finds there. That is why the ball wins. The important part "
    "is that the pointing direction is not missing: we can read it out of the model's internal state with a simple "
    "linear probe. It is there, but it fades before the answer is produced, so the model ignores it. "
    "How we know: (1) if we block the model's view of the fingertip area, the wrong answers become less wrong, and blocking "
    "a random area of the same size does nothing; (2) if we nudge the fingertip's internal representation toward the cup, "
    "the answer changes to the cup, and a random nudge does nothing. Both also hold on real photos.")
# flow: image -> reads fingertip area -> finds ball -> answer
y = 1.55
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.35, y, 1.9, 1.1, GREY, txt=["Image", [("hand + objects", False)]],
      size=13, color=INK, radius=0.15)
line(s, 2.3, y + 0.55, 2.75, y + 0.55, INK, 2, arrow=True)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 2.8, y, 2.2, 1.1, RED,
      txt=["Looks at the area", "around the fingertip"], size=13, radius=0.15)
line(s, 5.05, y + 0.55, 5.5, y + 0.55, INK, 2, arrow=True)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 5.55, y, 1.9, 1.1, RED, txt=["Finds the ball", "there"], size=13, radius=0.15)
line(s, 7.5, y + 0.55, 7.95, y + 0.55, INK, 2, arrow=True)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 8.0, y, 1.6, 1.1, BLACK, txt=["Answer:", "\u201cball\u201d"], size=13, radius=0.15)
# unused direction path
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 2.8, y + 1.45, 4.65, 0.7, WHITE, line=LIGHT,
      txt=[[("Pointing direction: ", True), ("present inside the model, but fades before the answer", False)]],
      size=12, color=MID, radius=0.2)
line(s, 1.3, y + 1.15, 1.3, y + 1.8, LIGHT, 2)
line(s, 1.3, y + 1.8, 2.75, y + 1.8, LIGHT, 2, arrow=True)
line(s, 7.5, y + 1.8, 8.8, y + 1.8, LIGHT, 2, dash=True)
text(s, 7.55, y + 1.9, 1.3, 0.3, [("ignored", 11, MID, True)])
text(s, 0.35, 4.0, 7.6, 0.8, [
    ([("How we know: ", True), ("hide the fingertip from the model and errors shrink; nudge what the model sees at the "
      "fingertip toward the cup and the answer flips to the cup. Random controls do nothing. Same on real photos.", False)],
     12, INK, False),
])

# ---------------- 3. Main idea 2 ----------------
s = new_slide(
    "A tiny edit fixes it, even on real photos",
    "Second main finding. Because the direction is already inside the model, we do not need to retrain it. "
    "We learn one tiny edit (a single direction, applied in the middle layers, the model itself is frozen) that keeps the "
    "pointing direction alive until the answer. We trained it only on simple drawn scenes. Then we tested it on real "
    "photos of people pointing (YouRefIt dataset) that it never saw. Where another object is nearer the fingertip, "
    "accuracy goes from .50 to .73 (95% confidence interval .66 to .80), and nothing gets worse where the target is "
    "nearest. This is the evidence that what we found on drawings is the real mechanism in real images. "
    "Replicated on a second set of photos and in a second model (Qwen2.5-VL-7B).")
text(s, 0.35, 1.35, 4.0, 3.4, [
    ([("The fix: ", True), ("one tiny learned edit inside the model (the model itself is unchanged) that keeps the "
      "pointing direction alive until the answer.", False)], 14, INK, False),
    ([("Trained only on simple drawings. ", True), ("Tested on 590 real photos of people pointing that it never saw.", False)],
     14, INK, False),
    ([("+23 points", True)], 28, RED, True),
    ("exactly where the model used to fail, with no harm elsewhere", 11, MID, False),
])
cd = CategoryChartData()
cd.categories = ["Another object nearer\nthe fingertip", "Target nearest\nthe fingertip"]
cd.add_series("Before", (0.50, 0.79))
cd.add_series("With the edit", (0.73, 0.80))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(4.7), Inches(1.25), Inches(4.9), Inches(3.35), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Accuracy on real photos"
for r in ch.chart_title.text_frame.paragraphs[0].runs:
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(12), True, FONT, INK
ch.has_legend = True
from pptx.enum.chart import XL_LEGEND_POSITION
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size, ch.legend.font.name = Pt(10), FONT
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 1.0, 0.0
va.visible = False
va.has_major_gridlines = False
ca = ch.category_axis
ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(10), FONT
ca.format.line.color.rgb = LIGHT
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, -10
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format, dl.number_format_is_linked = '.00', False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.bold, dl.font.name = Pt(12), True, FONT
for ser, col in zip(plot.series, (LIGHT, RED)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col

# ---------------- 4. Thesis plan ----------------
s = new_slide(
    "What the rest of the thesis does",
    "Close with the plan. Everything so far is in Qwen models, so the first step is another model family. Second, real "
    "photos where only the fingertip moves (we photograph them ourselves), which is the cleanest real-world test. Third, "
    "find exactly which parts of the model compute 'nearest' instead of 'along the finger'. Target: ICML submission, "
    "late January 2027. Ask Harry for his view on which second model and whether photographed pairs are needed.")
steps = [
    ("1", "Other AI models", "Does the same shortcut appear beyond the Qwen family?"),
    ("2", "Our own real photos", "Same scene, fingertip moved: the cleanest real-world test"),
    ("3", "The exact circuit", "Which parts compute \u201cnearest\u201d instead of \u201calong the finger\u201d"),
]
for i, (n, head, body) in enumerate(steps):
    x = 0.35 + i * 3.1
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.4, 2.85, 2.1, GREY, radius=0.08)
    shape(s, MSO_SHAPE.OVAL, x + 0.2, 1.6, 0.5, 0.5, RED, txt=n, size=16)
    text(s, x + 0.2, 2.25, 2.45, 1.2, [(head, 15, RED, True), (body, 12, INK, False)])
text(s, 0.35, 3.85, 7.6, 0.9, [
    ([("Goal: ", True), ("ICML submission, late January 2027.", False)], 14, INK, False),
    ([("Question for you: ", True), ("which second model family would convince reviewers most?", False)], 14, INK, False),
])

prs.save(OUT)
print("saved", OUT)
