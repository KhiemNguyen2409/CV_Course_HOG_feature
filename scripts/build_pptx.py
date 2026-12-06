"""Build HOG_presentation.pptx (outline v2, see CLAUDE.md) from the team template Sample-Presentation.pptx.

Keeps the template's title slide, content layout, background and logos, copies its 5-tab section navigator
onto every content slide and fills new content. Figures: figures/ (make_figures.py), figures/v2/
(make_figures_v2.py) and figures/paper/ (crop_paper_figures.py).

    python scripts/build_pptx.py --force
HOG_presentation.pptx is the user's master copy once they start editing it: archive it first
(archive/<version>_<date>/). This script refuses to overwrite it unless --force is given.
"""
import copy
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "Sample-Presentation.pptx"
OUT = ROOT / "HOG_presentation.pptx"
FIG = ROOT / "figures"
V2 = FIG / "v2"
PAPER = FIG / "paper"

if OUT.exists() and "--force" not in sys.argv:
    sys.exit(f"{OUT.name} exists (it may contain your edits). Archive it, then re-run with --force.")

# Section names (short noun phrases) and colours from the template's tab bar
SECTIONS = [
    ("Motivation", "EA6E23"),
    ("Background", "C00000"),
    ("HOG\nDescriptor", "4472C4"),
    ("Human\nDetection", "8EBF3F"),
    ("Discussion\n& Demo", "8E248D"),
]
APPENDIX_BAR = "7F7F7F"
TEXT = RGBColor(0x1F, 0x1F, 0x1F)
MUTED = RGBColor(0x5F, 0x5F, 0x5F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xEE, 0xF2, 0xF8)
HOGFILL = RGBColor(0xDC, 0xE6, 0xF4)
ORANGE, BLUE_PX, RED_PX = "E36C0A", "2F5FB3", "C62828"
MATH = "Cambria Math"

prs = Presentation(TEMPLATE)
CONTENT_LAYOUT = next(l for l in prs.slide_layouts if l.name == "Content slide 1")
TAB_GROUP = copy.deepcopy(
    next(sh for sh in prs.slides[3].shapes if sh.name == "Google Shape;547;p14")._element)


def rgb(hexstr):
    return RGBColor.from_string(hexstr)


# ---------------------------------------------------------------- tab bar
def add_tabs(slide, active):
    """active: section index, or None for appendix slides (all tabs inactive, grey bar)."""
    grp = copy.deepcopy(TAB_GROUP)
    slide.shapes._spTree.append(grp)
    tabs = [g for g in grp.findall(qn("p:grpSp"))]
    tabs.sort(key=lambda g: int(g.find(".//" + qn("a:off")).get("x")))
    for i, tab in enumerate(tabs):
        colour = SECTIONS[i][1]
        fills = [f for f in tab.iter(qn("a:srgbClr")) if f.get("val") != "010000"]
        for k, f in enumerate(fills):
            if i == active:
                f.set("val", colour if k < 2 else "FFFFFF")
            else:
                f.set("val", "FFFFFF" if k == 0 else colour)
        for txb in tab.iter(qn("p:txBody")):
            paras = txb.findall(qn("a:p"))
            text_ = "".join(t.text or "" for t in txb.iter(qn("a:t"))).strip()
            if not text_ or text_.isdigit():
                continue
            lines = SECTIONS[i][0].split("\n")
            first = paras[0]
            for extra in paras[1:]:
                txb.remove(extra)
            runs = first.findall(qn("a:r"))
            for r in runs[1:]:
                first.remove(r)
            for br in first.findall(qn("a:br")):
                first.remove(br)
            runs[0].find(qn("a:t")).text = lines[0]
            for line in lines[1:]:
                p = copy.deepcopy(first)
                p.find(qn("a:r")).find(qn("a:t")).text = line
                txb.append(p)
    for sp in grp.findall(qn("p:sp")):
        for f in sp.iter(qn("a:srgbClr")):
            if f.get("val") not in ("010000",):
                f.set("val", SECTIONS[active][1] if active is not None else APPENDIX_BAR)


# ---------------------------------------------------------------- text helpers
def _set_bullet(p, level=0):
    pPr = p._p.get_or_add_pPr()
    indent = 228600
    pPr.set("marL", str(indent * (level + 1)))
    pPr.set("indent", str(-indent))
    for tag in ("a:buNone", "a:buChar", "a:buFont"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Arial")
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", "•" if level == 0 else "–")


def _run(p, text_, size, bold_=False, italic=False, color=TEXT, font=None):
    r = p.add_run()
    r.text = text_
    f = r.font
    f.size = Pt(size)
    f.bold = bold_
    f.italic = italic
    f.color.rgb = color
    if font:
        f.name = font
    return r


def _fill(tf, paras, size, color, align, space):
    for i, spec in enumerate(paras):
        if isinstance(spec, str):
            spec = {"runs": [(spec, {})]}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = spec.get("align", align)
        p.space_after = Pt(spec.get("space", space))
        if spec.get("bullet"):
            _set_bullet(p, spec.get("level", 0))
        for t, st in spec["runs"]:
            _run(p, t, st.get("size", spec.get("size", size)), st.get("bold", spec.get("bold", False)),
                 st.get("italic", False), st.get("color", spec.get("color", color)), st.get("font"))


def text(slide, x, y, w, h, paras, size=16, color=TEXT, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT,
         space=6, name=None, margin=0.05):
    """paras: list of str | dict(runs=[(text, {style})], bullet=bool, level=int, size=, bold=, color=, align=)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    _fill(tf, paras, size, color, align, space)
    return tb


def B(*runs, **kw):
    """Bullet paragraph. runs: str or (text, style)."""
    return dict(runs=[r if isinstance(r, tuple) else (r, {}) for r in runs], bullet=True, **kw)


def P(*runs, **kw):
    return dict(runs=[r if isinstance(r, tuple) else (r, {}) for r in runs], **kw)


def bold(t, color=None):
    return (t, {"bold": True, **({"color": rgb(color)} if color else {})})


def col(t, color, **kw):
    return (t, {"color": rgb(color), **kw})


def math(t, size=None, color=None):
    return (t, {"font": MATH, **({"size": size} if size else {}), **({"color": rgb(color)} if color else {})})


def muted(t, **kw):
    return (t, {"italic": True, "color": MUTED, **kw})


def image(slide, path, x, y, w, h, align="center"):
    """Fit image inside the box keeping its aspect ratio. Returns the placed box."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    dw, dh = iw * scale, ih * scale
    dx = x + (w - dw) / 2 if align == "center" else x
    pic = slide.shapes.add_picture(str(path), Inches(dx), Inches(y), Inches(dw), Inches(dh))
    pic.name = Path(path).stem
    return dx, y, dw, dh


def caption(slide, x, y, w, t, align=PP_ALIGN.LEFT, size=11):
    return text(slide, x, y, w, 0.3, [P((t, {"italic": True}))], size=size, color=MUTED, align=align, space=0)


def box(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    if name:
        s.name = name
    return s


def box_text(shape, paras, size=14, color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.12):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    _fill(tf, paras, size, color, align, 4)


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=1.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    return c


def chain(slide, labels, x, y, w, h, gap=0.28, fills=None, size=13, lines=None):
    """Row of boxes joined by arrows. Returns the x of each box."""
    xs = []
    for i, lab in enumerate(labels):
        bx = x + i * (w + gap)
        xs.append(bx)
        c = box(slide, bx, y, w, h, fill=(fills[i] if fills else TINT), line=(lines[i] if lines else None))
        paras = [P(bold(part) if k == 0 else part, align=PP_ALIGN.CENTER, space=0,
                   size=size if k == 0 else size - 2) for k, part in enumerate(lab.split("\n"))]
        box_text(c, paras, size=size, anchor=MSO_ANCHOR.MIDDLE, margin=0.05)
        if i < len(labels) - 1:
            arrow(slide, bx + w + 0.02, y + h / 2, bx + w + gap - 0.02, y + h / 2)
    return xs


def table(slide, rows, x, y, w, col_w, size=13, head="4472C4", row_h=None):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                               Inches(row_h * len(rows) if row_h else 0.4 * len(rows))).table
    for c, cw in enumerate(col_w):
        t.columns[c].width = Inches(cw)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            runs = val if isinstance(val, list) else [(val, {})]
            for tx, st in runs:
                _run(p, tx, st.get("size", size), bold_=r == 0 or st.get("bold", False),
                     color=WHITE if r == 0 else st.get("color", TEXT), font=st.get("font"))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(head) if r == 0 else (TINT if r % 2 else WHITE)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return t


# ---------------------------------------------------------------- typeset equations (matplotlib mathtext, STIX)
import hashlib  # noqa: E402
import math as pymath  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["mathtext.fontset"] = "stix"
EQ_DIR = FIG / "eq"
EQ_DIR.mkdir(exist_ok=True)
EQ_DPI = 300


def render_eq(tex, size, color):
    """Render $tex$ at `size` pt to a transparent PNG (cached in figures/eq/)."""
    key = hashlib.md5(f"{tex}|{size}|{color}".encode()).hexdigest()[:12]
    path = EQ_DIR / f"eq_{key}.png"
    if not path.exists():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, f"${tex}$", fontsize=size, color="#" + color)
        fig.savefig(path, dpi=EQ_DPI, transparent=True, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return path


def eq(slide, tex, x, y, size=20, color="1F1F1F", w=None):
    """Place a typeset equation at its true point size; w: centre it in a box of this width."""
    path = render_eq(tex, size, color)
    iw, ih = Image.open(path).size
    dw, dh = iw / EQ_DPI, ih / EQ_DPI
    if w:
        x += (w - dw) / 2
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(dw), Inches(dh))
    pic.name = "Equation"
    return dw, dh


class Flow:
    """Stack text paragraphs and display equations top-down in one column (text heights are estimated)."""

    def __init__(self, slide, x, y, w):
        self.s, self.x, self.y, self.w = slide, x, y, w

    def p(self, *runs, size=14, bullet=False, space=4, color=TEXT, indent=0.0, **kw):
        spec = (B if bullet else P)(*runs, **kw)
        n = sum(len(r if isinstance(r, str) else r[0]) for r in runs)
        avail = self.w - indent - (0.3 if bullet else 0.0)
        lines = max(1, pymath.ceil(n / (avail * 72 / (size * 0.47))))
        h = lines * size * 1.2 / 72 + 0.02
        text(self.s, self.x + indent, self.y, self.w - indent, h, [spec], size=size, color=color, margin=0.0,
             space=0)
        self.y += h + space / 72
        return self

    def e(self, tex, size=20, color="1F1F1F", indent=0.3, space=8, center=False):
        _, dh = eq(self.s, tex, self.x + (0 if center else indent), self.y, size, color,
                   w=self.w if center else None)
        self.y += dh + space / 72
        return self

    def row(self, label, tex, label_w=1.3, size=14, eq_size=18, space=8, color="1F1F1F"):
        """Bold label on the left, equation on the right, centred on each other."""
        dh = Image.open(render_eq(tex, eq_size, color)).size[1] / EQ_DPI
        lh = size * 1.2 / 72
        text(self.s, self.x, self.y + max(0, (dh - lh) / 2), label_w, lh, [P(bold(label))], size=size,
             margin=0.0, space=0)
        eq(self.s, tex, self.x + label_w, self.y + max(0, (lh - dh) / 2), eq_size, color)
        self.y += max(dh, lh) + space / 72
        return self

    def gap(self, inch):
        self.y += inch
        return self


def new_slide(section, title):
    s = prs.slides.add_slide(CONTENT_LAYOUT)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    add_tabs(s, section)
    text(s, 0.49, 1.0, 12.3, 0.55, [P(bold(title))], size=26, margin=0.0, name="Title")
    return s


# ================================================================ cover
s1 = prs.slides[0]
for sh in s1.shapes:
    if sh.shape_type == 6:
        for t in sh._element.iter(qn("a:t")):
            if "DSP Course Project" in (t.text or ""):
                t.text = t.text.replace("DSP Course Project", "Computer Vision")
    elif sh.has_text_frame and sh.text_frame.text.startswith("Evaluation of YOLO26"):
        p = sh.text_frame.paragraphs[0]
        p.runs[0].text = "Histograms of Oriented Gradients (HOG) for Human Detection"
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        for extra in sh.text_frame.paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
    elif sh.has_text_frame and sh.text_frame.text.startswith("HCMUT"):
        p = sh.text_frame.paragraphs[0]
        p.runs[0].text = "HCMUT, December 2026"
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
    elif sh.name == "Picture 5":                  # team table was a picture with YOLO-project roles
        team_pic = sh
team_pic._element.getparent().remove(team_pic._element)
TEAM = [("Team member", "Student ID"),           # TODO(user): check members / IDs for this course
        ("Nguyễn Gia Khiêm", "2670128"), ("Nguyễn Hoàng Nam Anh", "2670118"),
        ("Nguyễn Văn Minh", "2670133"), ("Nguyễn Phúc Hoan", "2670124")]
team = s1.shapes.add_table(len(TEAM), 2, Inches(0.9), Inches(4.45), Inches(6.2), Inches(2.0)).table
team.columns[0].width = Inches(4.0)
team.columns[1].width = Inches(2.2)
for r, row in enumerate(TEAM):
    for c, val in enumerate(row):
        cell = team.cell(r, c)
        cell.text = val
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size = Pt(14)
        run.font.bold = r == 0
        run.font.color.rgb = TEXT
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb("DCE6F2") if r == 0 else WHITE

# ================================================================ 1 Motivation
s = new_slide(0, "1.1 Object detection: today and in 2005")
text(s, 0.5, 1.7, 6.0, 2.6, [
    P(bold("Today: "), "deep CNN detectors"),
    B("R-CNN [Girshick, 2014], YOLO [Redmon, 2016], SSD [Liu, 2016]"),
    B("Learn features end-to-end from huge labelled datasets on GPUs"),
    B("Built on ImageNet [Deng, 2009] and AlexNet [Krizhevsky, 2012]"),
], size=16)
text(s, 6.9, 1.7, 5.9, 2.6, [
    P(bold("Rewind to 2005: ", "EA6E23"), "none of that exists yet"),
    B("No ImageNet, no AlexNet, no deep detectors"),
    B("Features must be ", bold("designed by hand"), ", then fed to a simple classifier"),
    B(bold("The task: "), "given one photo, put a box around every pedestrian"),
], size=16)
TL_Y, X0, X1, Y0, Y1 = 5.05, 0.9, 12.4, 2000, 2017
def tx(year):
    return X0 + (year - Y0) / (Y1 - Y0) * (X1 - X0)
line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(X0), Inches(TL_Y), Inches(X1), Inches(TL_Y))
line.line.color.rgb = MUTED
line.line.width = Pt(2)
events = [(2001, "Viola–Jones\nHaar faces", True), (2003, "Viola et al.\nHaar pedestrians", False),
          (2004, "SIFT\n[Lowe]", True), (2005, "HOG\n[Dalal & Triggs]", False), (2009, "ImageNet", True),
          (2012, "AlexNet", False), (2014, "R-CNN", True), (2016, "YOLO, SSD", False)]
for year, label, up in events:
    hot = year == 2005
    d = 0.26 if hot else 0.16
    box(s, tx(year) - d / 2, TL_Y - d / 2, d, d, fill=rgb("EA6E23") if hot else MUTED, shape=MSO_SHAPE.OVAL)
    ly = TL_Y - 1.05 if up else TL_Y + 0.22
    text(s, tx(year) - 0.72, ly, 1.44, 0.95,
         [P(bold(str(year), "EA6E23" if hot else None), align=PP_ALIGN.CENTER, space=0)] +
         [P(part, align=PP_ALIGN.CENTER, size=12, color=TEXT if hot else MUTED, space=0)
          for part in label.split("\n")],
         size=14, anchor=MSO_ANCHOR.BOTTOM if up else MSO_ANCHOR.TOP)
text(s, 1.8, 6.35, 9.5, 0.4, [P(muted("Hand-crafted features era"), ("   →   ", {"color": MUTED}),
                                muted("learned features era (after 2012)"), align=PP_ALIGN.CENTER)], size=13)

s = new_slide(0, "1.2 Problem of pedestrian detection")
image(s, ROOT / "Dataset" / "001119.jpg", 6.3, 1.7, 6.55, 3.7)
caption(s, 6.3, 5.45, 6.55, "Our campus photo: different poses, clothing, cars, trees, shadows, small people")
text(s, 0.5, 1.7, 5.5, 4.8, [
    P(bold("People vary a lot in appearance")),
    B("Articulated body: many poses, arms and legs move"),
    B("Clothing of any colour and texture"),
    B("Cluttered backgrounds, difficult illumination"),
    B("Often small: maybe only 100–200 pixels on the target [Viola, 2003]"),
    P(bold("Requirement"), space=6),
    P("A ", bold("feature set"), " that separates the human form cleanly from the background, "
      "even in clutter and bad lighting [Dalal & Triggs, 2005, §1]."),
], size=16)

s = new_slide(0, "1.3 Features and classification")
xs = chain(s, ["Image window\n64×128 pixels", "Feature extractor\nφ: window → x", "Feature vector\nx ∈ ℝᴰ",
               "Classifier\nf(x) = wᵀx + b", "Decision\nperson / non-person"],
           0.5, 1.62, 2.25, 0.72, gap=0.26, size=14)
image(s, V2 / "feature_examples.png", 0.45, 2.5, 8.2, 3.25)
caption(s, 0.5, 5.75, 8.1, "Four feature extractors on the same window of our photo: very different vectors x")
image(s, V2 / "feature_space.png", 8.85, 2.45, 3.95, 3.3)
text(s, 0.5, 6.05, 12.3, 0.7, [
    P(bold("Feature: "), "numbers that describe the window.  ", bold("Good feature: "),
      "windows of the same class give close vectors, different classes are separable, "
      "and lighting or small shifts change x little.", size=14),
], size=14)

s = new_slide(0, "1.4 Viola–Jones detector: recap")
image(s, V2 / "viola_jones.png", 0.45, 1.6, 8.3, 2.85)
text(s, 8.95, 1.6, 3.9, 2.9, [
    P(bold("From the course [Viola & Jones, 2001]")),
    B("Haar features: sums of rectangles, fast with the ", bold("integral image")),
    B(bold("AdaBoost"), " picks a few good features"),
    B(bold("Cascade"), ": cheap stages reject the background early"),
    B("Sliding window over all positions and scales"),
], size=14)
image(s, PAPER / "viola_fig1_rect_filters.png", 0.5, 4.7, 2.4, 1.75)
caption(s, 0.5, 6.45, 2.4, "[Viola, 2003, Fig. 1]", size=10)
text(s, 3.1, 4.6, 4.6, 2.1, [
    P(bold("Same framework for pedestrians [Viola, Jones & Snow, 2003]")),
    B("Static images alone: about 10× more false positives than with ", bold("motion"),
      ", so they used two video frames [§2]"),
], size=14)
q = box(s, 7.9, 4.6, 4.95, 2.05, fill=rgb("FCE9DC"))
box_text(q, [
    P(bold("Why Haar works for faces but not for people")),
    B("Face: rigid, the dark/bright layout is always the same"),
    B("Person: pose and clothing change where the contrast is and its sign"),
    B("Need a feature for ", bold("shape"), " that tolerates small shifts → change the feature, keep the framework"),
], size=13)

s = new_slide(0, "1.5 From edge directions to HOG")
k = box(s, 0.5, 1.62, 12.3, 1.2, fill=rgb("E6EDF8"))
box_text(k, [
    P(bold("Key observation [Dalal & Triggs, 2005, §3]", "1F4E9A"), size=15),
    P("Local shape is well described by the ", bold("distribution of local gradient directions"),
      ", even without knowing exactly where the edges are. Builds on orientation histograms "
      "[Freeman & Roth, 1995], SIFT [Lowe, 2004] and Shape Contexts [Belongie et al., 2001], but on a ",
      bold("dense grid"), " with no keypoint detector.", size=14),
])
chain(s, ["Image window", "HOG\nfeature extractor", "3780-D vector x", "Linear SVM\nf(x) = wᵀx + b",
          "Person /\nnon-person"], 0.5, 3.1, 2.25, 0.8, gap=0.26,
      fills=[TINT, HOGFILL, TINT, TINT, TINT], lines=[None, rgb("4472C4"), None, None, None], size=14)
words = [("H", "istograms", "votes counted in bins", "2.2"), ("O", "riented", "direction θ of the gradient", "2.1"),
         ("G", "radients", "derivative of the intensity", "2.1")]
for i, (L, rest, what, ref) in enumerate(words):
    x = 0.9 + i * 4.0
    c = box(s, x, 4.3, 3.6, 2.15, fill=WHITE, line=rgb("4472C4"))
    box_text(c, [P(bold(L, "4472C4"), (rest, {"bold": True}), size=26, align=PP_ALIGN.CENTER, space=6),
                 P(what, size=15, align=PP_ALIGN.CENTER, space=6),
                 P(muted(f"→ Section {ref}"), size=13, align=PP_ALIGN.CENTER)], anchor=MSO_ANCHOR.MIDDLE)
caption(s, 0.5, 6.5, 12.3, "Histograms of Oriented Gradients: the name lists the three tools of Section 2", size=12)

# ================================================================ 2 Background
s = new_slide(1, "2.1 Image gradient")
image(s, FIG / "intensity_profile.png", 0.45, 1.55, 8.3, 2.3)
f = Flow(s, 0.5, 3.95, 8.2)
f.p(bold("Partial derivatives"), " (centred difference, mask [−1, 0, 1], no smoothing)", size=15, space=4)
f.e(r"G_x = I(x+1,\,y) - I(x-1,\,y), \qquad G_y = I(x,\,y+1) - I(x,\,y-1)", size=19)
f.p(bold("Gradient"), ": magnitude = edge strength; orientation = direction of the steepest increase, "
    "normal to the edge → the ", bold("“Oriented”", "4472C4"), " in HOG", size=15, space=4)
f.e(r"\nabla I = (G_x,\, G_y), \qquad |\nabla I| = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \mathrm{atan2}(G_y,\, G_x)",
    size=19)
f.p(muted("I: grey value; x, y: column and row (y points down). Directional derivative: Appendix A2"), size=12)
image(s, FIG / "gradient_arrows.png", 8.95, 1.55, 3.9, 4.2)
caption(s, 8.95, 5.8, 3.9, "∇I on a 20×20 patch of our photo (head and shoulder)", align=PP_ALIGN.CENTER)

s = new_slide(1, "2.2 Histogram and weighted histogram")
HX, HW, HY = [2.75, 6.1, 9.45], 3.1, 2.45          # three histogram columns
heads = [("Intensity histogram", "known from class: count grey levels"),
         ("Orientation histogram", "count θ instead of I"),
         ("Weighted histogram", "each pixel adds |∇I| instead of 1")]
text(s, 0.45, 1.6, 2.1, 0.75, [P(bold("One 8×8 cell")), P(muted("grey = I,  arrow = ∇I"), size=12)],
     size=15, align=PP_ALIGN.CENTER)
image(s, V2 / "hist_cell.png", 0.5, HY + 0.1, 2.0, 2.0)
for i, (h, sub) in enumerate(heads):
    text(s, HX[i], 1.6, HW, 0.75, [P(bold(f"{i + 1}  {h}")), P(muted(sub), size=12)],
         size=15, align=PP_ALIGN.CENTER)
for i, name in enumerate(["hist_intensity", "hist_theta", "hist_weighted"]):
    image(s, V2 / f"{name}.png", HX[i], HY, HW, 2.17)
for xa, xb in [(2.52, 2.73), (5.87, 6.08), (9.22, 9.43)]:
    arrow(s, xa, HY + 1.1, xb, HY + 1.1)
for i, tex in enumerate([r"h_k = \sum_i \mathbf{1}[I_i \in \mathrm{bin}\ k]",
                         r"h_j = \sum_i \mathbf{1}[\theta_i \in \mathrm{bin}\ j]",
                         r"h_j = \sum_i \,|\nabla I_i|\; \mathbf{1}[\theta_i \in \mathrm{bin}\ j]"]):
    eq(s, tex, HX[i], 4.85, 17, BLUE_PX if i == 2 else "1F1F1F", w=HW)
text(s, 0.5, 5.85, 12.3, 0.4, [
    P("Same 64 pixels → histogram 3 is the ", bold("cell histogram of HOG"), " (Section 3.4)",
      align=PP_ALIGN.CENTER)], size=15)
caption(s, 0.5, 6.3, 12.3, "1[·] = 1 if true, else 0;   9 bins of 20° over 0–180°", size=12,
        align=PP_ALIGN.CENTER)

# ================================================================ 3 HOG descriptor
s = new_slide(2, "3.1 HOG pipeline")
labels = ["Input\nimage", "Gamma &\ncolour norm.", "Compute\ngradients", "Weighted vote\ninto cells",
          "Normalize over\nblocks", "Collect HOGs\nover window", "Linear\nSVM", "Person /\nnon-person"]
fills = [TINT, TINT, HOGFILL, HOGFILL, HOGFILL, HOGFILL, TINT, TINT]
lines = [None, None] + [rgb("4472C4")] * 4 + [None, None]
bw, gap, y0 = 1.33, 0.24, 2.1
xs = chain(s, labels, 0.5, y0, bw, 0.95, gap=gap, fills=fills, lines=lines, size=12)
# bracket over the HOG stages
x_a, x_b = xs[1], xs[5] + bw
br = box(s, x_a, 1.62, x_b - x_a, 0.36, fill=rgb("4472C4"))
box_text(br, [P(bold("HOG feature extractor  →  one vector x per window", "FFFFFF"), align=PP_ALIGN.CENTER)],
         size=13, anchor=MSO_ANCHOR.MIDDLE, margin=0.02)
thumbs = ["thumb_input", "thumb_gamma", "thumb_grad", "thumb_cells", "thumb_block", "thumb_hog"]
for i, t in enumerate(thumbs):
    image(s, V2 / f"{t}.png", xs[i], 3.2, bw, 2.45)
steps = ["", "optional\n(Appendix A1)", "Step 1\n3.2–3.3", "Step 2\n3.4", "Step 3\n3.5", "Step 4\n3.6",
         "Classifier\nSection 4", ""]
for i, t in enumerate(steps):
    if t:
        text(s, xs[i] - 0.05, 5.72, bw + 0.1, 0.6,
             [P(bold(t.split("\n")[0], "4472C4" if i in (2, 3, 4, 5) else None), align=PP_ALIGN.CENTER, space=0),
              P(t.split("\n")[1], align=PP_ALIGN.CENTER, size=12, color=MUTED)], size=13)
caption(s, 0.5, 6.45, 12.3, "Feature extraction and object detection chain, after [Dalal & Triggs, 2005, Fig. 1]; "
        "thumbnails from our 64×128 window")

s = new_slide(2, "3.2 Gradient computation: Gx and Gy")
image(s, V2 / "grad_zoom.png", 0.4, 1.5, 12.45, 3.6)
f = Flow(s, 0.5, 5.15, 8.9)
f.p(bold("Centred difference on the real grey values of the orange cell (pixel in the dashed box)"), size=14,
    space=4)
f.e(r"G_x = I(x+1) - I(x-1) = 17 - 58 = -41", size=18, color=BLUE_PX, space=3)
f.e(r"G_y = I(y+1) - I(y-1) = 155 - 11 = 144", size=18, color=RED_PX, space=3)
f.p(muted("Blue boxes: left and right neighbours; red boxes: upper and lower neighbours. "
          "Colour photos: keep the channel with the largest |∇I| [§6.2]"), size=11)
text(s, 9.45, 5.12, 3.4, 0.3, [P(bold("Smoothing first? "), "σ = 0 keeps fine edges")], size=12)
image(s, V2 / "grad_sigma.png", 9.55, 5.42, 3.3, 1.3)

s = new_slide(2, "3.3 Gradient magnitude and orientation")
image(s, V2 / "grad_magphase.png", 0.4, 1.5, 12.45, 3.45)
f = Flow(s, 0.5, 5.0, 9.7)
f.p(bold("Overlay Gx and Gy: two numbers per pixel"), " (blue pixel)", size=14, space=3)
f.e(r"|\nabla I| = \sqrt{G_x^2 + G_y^2} = \sqrt{(-41)^2 + 144^2} = \sqrt{22417} \approx 150", size=17,
    color=BLUE_PX, space=2)
f.e(r"\theta = \mathrm{atan2}(G_y,\, G_x)\ \mathrm{mod}\ 180^\circ = \mathrm{atan2}(144,\,-41) = 105.9^\circ"
    r" \approx 106^\circ", size=17, color=BLUE_PX, space=3)
f.p(muted("Unsigned: θ and θ + 180° are the same edge [§6.3]. y points down, so θ turns clockwise from the x axis."),
    size=11)
image(s, V2 / "grad_arrows_cell.png", 10.4, 4.95, 2.45, 1.8)

s = new_slide(2, "3.4 Orientation binning in a cell")
image(s, FIG / "vote_pixels.png", 0.35, 1.5, 9.3, 4.05)
f = Flow(s, 0.45, 5.62, 9.3)
f.e(r"\mathrm{Blue}:\ \theta = 106^\circ,\ |\nabla I| = 150 \ \ \rightarrow\ \ "
    r"h_{90}\ {+}{=}\ 150\,(1 - 16/20) = 30, \quad h_{110}\ {+}{=}\ 150\,(1 - 4/20) = 120",
    size=15, color=BLUE_PX, indent=0, space=4)
f.e(r"\mathrm{Red}:\ \theta = 175^\circ,\ |\nabla I| = 98 \ \ \rightarrow\ \ "
    r"h_{170}\ {+}{=}\ 98\,(1 - 5/20) = 73.5, \quad h_{10}\ {+}{=}\ 98\,(1 - 15/20) = 24.5"
    r"\quad (190^\circ \equiv 10^\circ)", size=15, color=RED_PX, indent=0)
image(s, V2 / "locator.png", 9.85, 1.5, 3.0, 1.4)
f = Flow(s, 9.85, 3.05, 3.0)
f.p(bold("Vote of one pixel"), size=14, space=4)
f.e(r"h_j \leftarrow h_j + |\nabla I| \left(1 - \dfrac{|\theta - c_j|}{\Delta}\right)", size=16, indent=0, space=4)
f.p(muted("for the two bin centres cⱼ nearest to θ"), size=11, space=6)
f.p(math("θ"), ": unsigned direction, 0–180°", bullet=True, size=13, space=2)
f.p(math("cⱼ"), ": bin centres 10°, 30°, …, 170°", bullet=True, size=13, space=2)
f.p(math("Δ"), " = 180°/9 = 20°: bin width", bullet=True, size=13, space=2)
f.p("The two weights sum to 1", bullet=True, size=13, space=2)
f.p("Cell = 8×8 pixels → 9 numbers", bullet=True, size=13, space=2)

s = new_slide(2, "3.5 Block normalization")
image(s, V2 / "block_grid.png", 0.4, 1.5, 3.5, 3.2)
f = Flow(s, 0.45, 4.75, 3.55)
f.p(bold("Block"), " = 2×2 cells → vector v, 36 values", size=13, space=4)
f.row("L2-norm", r"\mathbf{v} \leftarrow \dfrac{\mathbf{v}}{\sqrt{\|\mathbf{v}\|_2^2 + \varepsilon^2}}",
      label_w=0.95, size=13, eq_size=17, space=4)
f.row("L2-Hys", r"v_i \leftarrow \min(v_i,\ 0.2)", label_w=0.95, size=13, eq_size=17, space=2)
f.p("after L2-norm, then L2-norm again", size=12, indent=0.95, space=4)
f.p(muted("ε: small constant, avoids ÷0 on empty patches"), size=11)
image(s, V2 / "block_contrast.png", 4.1, 1.5, 8.75, 4.6)
caption(s, 4.1, 6.15, 8.75, "The blue block of our window, at normal contrast and darkened × 0.4: "
        "after normalization both give the same vector. Other schemes: Appendix A4")

s = new_slide(2, "3.6 HOG descriptor vector")
image(s, V2 / "hog_vector.png", 0.4, 1.5, 8.7, 4.05)
text(s, 0.5, 5.65, 8.6, 1.1, [
    B("Blocks are read in a fixed order, so position k of x always means the same place and orientation "
      "in the window: this is what lets a linear SVM weight each part of the body"),
    B("Each cell appears in up to 4 blocks, each time normalized differently"),
], size=13)
image(s, V2 / "glyph_build.png", 9.3, 1.5, 3.55, 1.6)
box(s, 9.3, 3.25, 3.55, 3.45)
f = Flow(s, 9.42, 3.35, 3.35)
f.p(bold("Descriptor length"), size=15, space=6)
f.e(r"N = \left(\dfrac{W}{C} - B + 1\right)\left(\dfrac{H}{C} - B + 1\right) B^2 K", size=15, indent=0, space=6)
f.p(math("W × H"), " = 64 × 128: window", size=12, space=1)
f.p(math("C"), " = 8: cell size (pixels)", size=12, space=1)
f.p(math("B"), " = 2: cells per block side", size=12, space=1)
f.p(math("K"), " = 9: orientation bins", size=12, space=8)
f.e(r"N = 7 \cdot 15 \cdot 4 \cdot 9 = 3780", size=18, indent=0)

s = new_slide(2, "3.7 HOG summary")
rows = [
    ["Step", "Operation", "Key equation", "Default [Dalal & Triggs, 2005]"],
    ["1  Gradients", "centred difference, no smoothing", "",
     "mask [−1, 0, 1], σ = 0; colour: channel with the largest |∇I|"],
    ["2  Orientation binning", "magnitude-weighted vote, split between the 2 nearest bins", "",
     "8×8-pixel cells, 9 bins over 0–180° (unsigned)"],
    ["3  Block normalization", "overlapping blocks of 2×2 cells, then clip at 0.2 and repeat", "",
     "16×16-pixel blocks, stride 8, L2-Hys"],
    ["4  Descriptor", "concatenate all blocks of the window", "", "64×128 window → 3780 values"],
    ["Classifier", "linear SVM on x", "", "soft margin, C = 0.01 [§6.6]"],
]
RH, TY, HH = 0.72, 1.6, 0.45
t = table(s, rows, 0.5, TY, 12.3, [2.3, 3.3, 3.4, 3.3], size=13, row_h=RH)
t.rows[0].height = Inches(HH)
for r in range(1, len(rows)):
    t.rows[r].height = Inches(RH)
TY -= RH - HH  # so that TY + r * RH is the top of row r
key_eqs = [r"\nabla I = (G_x,\, G_y),\ \ |\nabla I|,\ \ \theta",
           r"h_j \leftarrow h_j + |\nabla I| \left(1 - \dfrac{|\theta - c_j|}{\Delta}\right)",
           r"\mathbf{v} \leftarrow \dfrac{\mathbf{v}}{\sqrt{\|\mathbf{v}\|_2^2 + \varepsilon^2}}",
           r"N = 105 \times 36 = 3780",
           r"f(\mathbf{x}) = \mathbf{w}^{T}\mathbf{x} + b"]
for r, tex in enumerate(key_eqs, start=1):
    dh = Image.open(render_eq(tex, 15, "1F1F1F")).size[1] / EQ_DPI
    eq(s, tex, 6.18, TY + r * RH + (RH - dh) / 2, 15)
text(s, 0.5, 6.05, 12.3, 0.7, [
    P(bold("Four conclusions [§7]: "), "fine-scale gradients, fine orientation binning, relatively coarse spatial "
      "binning, and high-quality local contrast normalization in overlapping blocks."),
], size=14)

# ================================================================ 4 Human detection
s = new_slide(3, "4.1 Training of HOG + linear SVM")
steps = [("Positives", "1239 person windows\n+ mirrors = 2478", V2 / "train_pos.png"),
         ("Negatives", "12180 random patches\nfrom 1218 person-free photos", V2 / "train_neg.png"),
         ("Train linear SVM", "on 3780-D HOG vectors\nSVMLight, C = 0.01", V2 / "feature_space.png"),
         ("Hard negatives", "scan the negative photos,\nkeep the false positives", V2 / "train_hard.png"),
         ("Re-train once", "initial + hard negatives\n+5% at 10⁻⁴ FPPW", FIG / "hog_glyph.png")]
bw, gap, y0 = 2.25, 0.26, 1.6
for i, (t, body, img) in enumerate(steps):
    x = 0.5 + i * (bw + gap)
    c = box(s, x, y0, bw, 1.0, fill=rgb("EAF3DD"))
    box_text(c, [P(bold(t), size=15, align=PP_ALIGN.CENTER, space=2),
                 P(body, size=11, align=PP_ALIGN.CENTER)], anchor=MSO_ANCHOR.MIDDLE, margin=0.05)
    if i < len(steps) - 1:
        arrow(s, x + bw + 0.02, y0 + 0.5, x + bw + gap - 0.02, y0 + 0.5)
    image(s, img, x, 2.75, bw, 1.85)
caps = ["INRIA Person crops", "random 64×128 patches", "separating hyperplane (schematic)",
        "found by OpenCV's INRIA-trained detector", "HOG of a window"]
for i, t in enumerate(caps):
    caption(s, 0.5 + i * (bw + gap), 4.65, bw, t, align=PP_ALIGN.CENTER, size=10)
caption(s, 0.5, 5.0, 12.3, "Training procedure and numbers: [Dalal & Triggs, 2005, §4, §6.6]. Images: our run on the "
        "INRIA Person data (Hugging Face mirror)")
text(s, 0.5, 5.4, 12.3, 1.3, [
    B("Every training window → HOG vector x with label y = +1 (person) or −1 (non-person); the SVM finds w, b "
      "with the largest margin (Appendix A5)"),
    B("Positives come from ", bold("INRIA"), ", a new dataset of 1805 people in varied poses, because the older "
      "MIT set was too easy for HOG (Appendix A9)"),
], size=14)

s = new_slide(3, "4.2 Detection: image pyramid, sliding window and NMS")
image(s, V2 / "detection_steps.png", 0.4, 1.5, 12.45, 3.6)
for i, (t, body) in enumerate([
        ("1. Image pyramid", "Shrink the image by a factor s = 1.05 per level; the window stays 64×128. "
                             "People of every size match the window at some level."),
        ("2. Sliding window + score", "Move the window with a stride of 8 px; each window → HOG x → "
                                      "f(x) = wᵀx + b. Keep the windows with f(x) > 0."),
        ("3. Non-maximum suppression", "One person fires many overlapping windows: keep the highest score, "
                                       "drop windows that overlap it (IoU > 0.4). Appendix A6–A7")]):
    c = box(s, 0.5 + i * 4.15, 4.6, 3.95, 1.5)
    box_text(c, [P(bold(t), size=14, space=2), P(body, size=12)])
caption(s, 0.5, 6.2, 12.3, "OpenCV's HOG people detector (INRIA-trained) on our campus photo, upscaled 2×. "
        "Dalal & Triggs run “conventional non-maximum suppression” on the output pyramid [Fig. 1]", size=10)

# ================================================================ 5 Discussion & demo
s = new_slide(4, "5.1 Strengths and limitations of HOG")
image(s, V2 / "robustness.png", 0.4, 1.5, 7.6, 2.95)
caption(s, 0.5, 4.45, 7.5, "SVM score of OpenCV's HOG detector for one INRIA crop under changes (our experiment)",
        size=10)
image(s, PAPER / "dalal_fig6_svm_weights.png", 0.4, 4.8, 7.6, 1.6)
caption(s, 0.5, 6.4, 7.5, "Positive SVM weights sit on the head, shoulders and feet contour "
        "[Dalal & Triggs, 2005, Fig. 6]", size=10)
text(s, 8.2, 1.55, 4.65, 2.6, [
    P(bold("Strengths", "2E7D32")),
    B(bold("Illumination, contrast"), ": block normalization (darker, low contrast: still a person)"),
    B(bold("Small shifts and poses"), ": coarse 8×8 cells"),
    B(bold("Shape"), ": the SVM uses the silhouette contour"),
    B(bold("Simple, fast"), ": one dot product per window"),
], size=13)
text(s, 8.2, 4.25, 4.65, 2.5, [
    P(bold("Limitations", RED_PX)),
    B(bold("Rotation"), ": a tilted person scores below 0"),
    B(bold("Occlusion"), ": hiding the legs lowers the score"),
    B(bold("Fixed window"), ": one aspect ratio, needs a pyramid"),
    B(bold("Strong textures"), ": text and railings give false positives (Demo)"),
], size=13)

s = new_slide(4, "5.2 HOG in later work and today")
rows = [
    ["Year", "Work", "Role of HOG"],
    ["2008 / 2010", "Deformable Part Models [Felzenszwalb et al., 2010]",
     "HOG root filter + HOG part filters that may move"],
    ["2009", "Integral Channel Features [Dollár et al., 2009]",
     "gradient-orientation histogram channels + boosting"],
    ["2012", "Pedestrian detection benchmark [Dollár et al., 2012]", "HOG + linear SVM as a reference baseline"],
    ["today", "OpenCV, scikit-image, dlib",
     "cv2.HOGDescriptor people detector; skimage.feature.hog; dlib's frontal face detector (HOG + linear SVM)"],
]
table(s, rows, 0.5, 1.65, 8.2, [1.3, 3.4, 3.5], size=12, row_h=0.72, head="8E248D")
text(s, 0.5, 5.4, 8.2, 1.3, [
    B("Still useful where there is no GPU or little training data, and as an interpretable baseline"),
    B("CNN detectors replaced it for accuracy after 2012 (Section 1.1)"),
], size=14)
image(s, V2 / "face_hog.png", 8.95, 1.6, 3.9, 2.1)
caption(s, 8.95, 3.7, 3.9, "HOG of a face: the feature behind dlib's face detector", align=PP_ALIGN.CENTER, size=10)
image(s, FIG / "hog_glyph.png", 8.95, 4.05, 3.9, 2.4)
caption(s, 8.95, 6.45, 3.9, "skimage.feature.hog on our window", align=PP_ALIGN.CENTER, size=10)

s = new_slide(4, "Demo: detection on campus photos")
image(s, V2 / "results_campus.png", 0.4, 1.5, 12.45, 3.85)
text(s, 0.5, 5.45, 12.3, 1.3, [
    B("OpenCV's HOG people detector (trained on INRIA), photos upscaled 2×, NMS with IoU 0.4"),
    B("Left: the walking woman in the centre is missed. INRIA people are upright at eye level; our camera looks "
      "down from above"),
    B("Right: many boxes on the banner: its text and frame have strong vertical edges, like a silhouette"),
], size=14)

s = new_slide(4, "Demo: HOG explorer and notebook")
text(s, 0.5, 1.7, 6.3, 4.8, [
    P(bold("Interactive HOG explorer"), " (HTML deck)"),
    B("Click any cell of the photo: its gradients, histogram and normalized block"),
    B("Change the cell size and the number of bins: the glyph image is recomputed"),
    P(bold("Notebook"), " demo/HOG_demo.ipynb", space=6),
    B("Gradients → cell histograms → L2-Hys → HOG → detector, on our own photos"),
    B("Same code as every figure of this talk (scripts/)"),
], size=16)
image(s, FIG / "detection.png", 7.0, 1.7, 5.85, 3.4)
caption(s, 7.0, 5.15, 5.85, "Detector output from the notebook", align=PP_ALIGN.CENTER)

s = new_slide(4, "References")
refs = [
    "N. Dalal, B. Triggs. Histograms of Oriented Gradients for Human Detection. CVPR 2005.",
    "P. Viola, M. Jones. Rapid Object Detection using a Boosted Cascade of Simple Features. CVPR 2001.",
    "P. Viola, M. Jones, D. Snow. Detecting Pedestrians Using Patterns of Motion and Appearance. ICCV 2003.",
    "D. G. Lowe. Distinctive Image Features from Scale-Invariant Keypoints. IJCV 60(2), 2004.",
    "W. T. Freeman, M. Roth. Orientation Histograms for Hand Gesture Recognition. FG Workshop 1995.",
    "S. Belongie, J. Malik, J. Puzicha. Matching Shapes. ICCV 2001.",
    "C. Papageorgiou, T. Poggio. A Trainable System for Object Detection. IJCV 38(1), 2000.",
    "P. Felzenszwalb, R. Girshick, D. McAllester, D. Ramanan. Object Detection with Discriminatively Trained "
    "Part-Based Models. IEEE TPAMI 32(9), 2010.",
    "P. Dollár, Z. Tu, P. Perona, S. Belongie. Integral Channel Features. BMVC 2009.",
    "P. Dollár, C. Wojek, B. Schiele, P. Perona. Pedestrian Detection: An Evaluation of the State of the Art. "
    "IEEE TPAMI 34(4), 2012.",
    "D. E. King. Dlib-ml: A Machine Learning Toolkit. JMLR 10, 2009.",
    "J. Deng et al. ImageNet: A Large-Scale Hierarchical Image Database. CVPR 2009.",
    "A. Krizhevsky, I. Sutskever, G. Hinton. ImageNet Classification with Deep CNNs. NeurIPS 2012.",
    "R. Girshick et al. Rich Feature Hierarchies for Accurate Object Detection (R-CNN). CVPR 2014.",
    "J. Redmon et al. You Only Look Once: Unified, Real-Time Object Detection. CVPR 2016.",
    "W. Liu et al. SSD: Single Shot MultiBox Detector. ECCV 2016.",
    "Software: OpenCV cv2.HOGDescriptor; scikit-image skimage.feature.hog. Data: INRIA Person (Hugging Face mirror).",
]
text(s, 0.5, 1.6, 12.3, 5.1, [P(f"[{i + 1}]  {r}", space=2) for i, r in enumerate(refs)], size=11)

# ================================================================ Appendix
s = new_slide(None, "Appendix")
apx = [("A1", "Gamma and colour normalization"), ("A2", "Directional derivative"),
       ("A3", "Orientation binning and interpolation"), ("A4", "Block normalization schemes"),
       ("A5", "SVM and linear SVM"), ("A6", "Image pyramid and sliding window"),
       ("A7", "Non-maximum suppression"), ("A8", "Parameter study of the paper"), ("A9", "MIT and INRIA datasets")]
text(s, 0.9, 1.8, 11.5, 4.8, [P(bold(a + "  "), t, space=8) for a, t in apx], size=18)
text(s, 0.9, 6.2, 11.5, 0.4, [P(muted("Background for the HOG pipeline, for reading after the talk"))], size=13)

s = new_slide(None, "A1 Gamma and colour normalization")
image(s, V2 / "app_gamma.png", 0.4, 1.5, 5.4, 5.1)
f = Flow(s, 6.1, 1.6, 6.7)
f.p(bold("Gamma (power law) compression"), ", with I scaled to [0, 1]", size=15, space=4)
f.e(r"I_{\mathrm{out}} = I^{\gamma}, \qquad \gamma = 0.5:\ \ I_{\mathrm{out}} = \sqrt{I}", size=20, space=4)
f.p("Square root brightens dark regions. Log compression is stronger:", size=14, space=4)
f.e(r"I_{\mathrm{out}} = \log(1 + I)", size=20, space=10)
f.p(bold("Colour gradient"), size=15, space=3)
f.p("Compute ∇ in R, G and B separately; keep, per pixel, the channel with the largest norm [§6.2]", bullet=True,
    size=14, space=8)
f.e(r"\nabla I(p) = \nabla I_{c^*}(p), \qquad c^* = \arg\max_{c \in \{R,G,B\}} |\nabla I_c(p)|", size=17,
    space=10)
f.p(bold("Effect on the detector [§6.1]"), size=15, space=3)
f.p("Only a modest effect: block normalization does a similar job later", bullet=True, size=14, space=2)
f.p("√ gamma: +1% at 10⁻⁴ FPPW; log: −2%", bullet=True, size=14, space=2)
f.p("RGB ≈ LAB; grayscale only: −1.5%", bullet=True, size=14, space=2)

s = new_slide(None, "A2 Directional derivative")
image(s, V2 / "app_dirderiv.png", 0.4, 1.5, 7.4, 2.85)
f = Flow(s, 0.5, 4.45, 7.4)
f.p(bold("Rate of change along a unit vector u"), " (|u| = 1, α: angle between u and ∇I)", size=14, space=4)
f.e(r"D_{\mathbf{u}} I = \lim_{h \to 0} \dfrac{I(\mathbf{p} + h\mathbf{u}) - I(\mathbf{p})}{h}"
    r" = \nabla I \cdot \mathbf{u} = |\nabla I| \cos\alpha", size=18, space=6)
f.p("Maximum |∇I| at α = 0: ∇I points to the steepest increase", bullet=True, size=14, space=2)
f.p("Zero at α = 90°: along the edge the intensity does not change → the edge is normal to ∇I", bullet=True,
    size=14, space=2)
k = box(s, 8.1, 1.6, 4.75, 3.0)
box_text(k, [
    P(bold("Why HOG needs only |∇I| and θ")),
    P("Knowing ∇I gives the change in ", bold("every"), " direction through ", math("|∇I| cos α"),
      ". So two numbers per pixel, magnitude and orientation, describe the local edge completely.", size=14),
], anchor=MSO_ANCHOR.MIDDLE)

s = new_slide(None, "A3 Orientation binning and interpolation")
image(s, FIG / "vote_example.png", 0.4, 1.5, 6.6, 3.0)
f = Flow(s, 0.5, 4.6, 6.7)
f.row("Bin centres", r"c_j = \left(j + \dfrac{1}{2}\right)\Delta, \quad \Delta = \dfrac{180^\circ}{K},"
      r"\quad j = 0, \ldots, K-1", label_w=1.45, size=14, eq_size=17, space=6)
f.row("Linear vote", r"h_j \leftarrow h_j + |\nabla I| \left(1 - \dfrac{|\theta - c_j|}{\Delta}\right)",
      label_w=1.45, size=14, eq_size=17, space=6)
f.p(bold("Wrap-around  "), "θ near 0° or 180° splits its vote between the first and last bin", size=13)
text(s, 7.3, 1.6, 5.5, 5.1, [
    P(bold("Choices studied by Dalal & Triggs [§6.3]")),
    B(bold("Interpolation"), ": votes are interpolated bilinearly between neighbouring bin centres in both "
      "orientation and position (to reduce aliasing)"),
    B(bold("Vote weight"), ": |∇I| works best; its square or square root are slightly worse; binary edge "
      "presence: −5% at 10⁻⁴ FPPW"),
    B(bold("Number of bins"), ": better up to about 9, little change beyond"),
    B(bold("Unsigned vs signed"), ": 0–180° beats 0–360° for people, even with twice the bins; the sign of "
      "contrast depends on clothing and background. Sign helps for cars and motorbikes"),
], size=14)

s = new_slide(None, "A4 Block normalization schemes")
image(s, V2 / "app_norms.png", 0.4, 1.5, 6.4, 5.1)
f = Flow(s, 7.0, 1.55, 5.85)
f.p(bold("Schemes compared [§6.4]"), size=15, space=4)
f.row("L1-norm", r"\mathbf{v} \leftarrow \dfrac{\mathbf{v}}{\|\mathbf{v}\|_1 + \varepsilon}", label_w=1.1,
      eq_size=16, space=3)
f.row("L1-sqrt", r"\mathbf{v} \leftarrow \sqrt{\dfrac{\mathbf{v}}{\|\mathbf{v}\|_1 + \varepsilon}}", label_w=1.1,
      eq_size=16, space=3)
f.row("L2-norm", r"\mathbf{v} \leftarrow \dfrac{\mathbf{v}}{\sqrt{\|\mathbf{v}\|_2^2 + \varepsilon^2}}", label_w=1.1,
      eq_size=16, space=3)
f.row("L2-Hys", r"v_i \leftarrow \min(v_i,\ 0.2)\ \ \mathrm{between\ two\ L2\ steps}", label_w=1.1,
      eq_size=16, space=4)
f.e(r"\|\mathbf{v}\|_1 = \sum_i |v_i|, \qquad \|\mathbf{v}\|_2 = \sqrt{\sum_i v_i^2}", size=14, indent=1.1,
    color="5F5F5F", space=8)
f.p(bold("Results at 10⁻⁴ FPPW"), size=15, space=3)
f.p("L2-Hys, L2-norm and L1-sqrt: equally good", bullet=True, size=13, space=1)
f.p("L1-norm: −5%;  no normalization: −27%", bullet=True, size=13, space=1)
f.p("Overlap: each cell in 4 blocks raises detection from 84% to 89% [§7]", bullet=True, size=13, space=3)
f.p(muted("L1-sqrt treats v as a probability distribution; L2-Hys as in SIFT [Lowe, 2004]"), size=11)

s = new_slide(None, "A5 SVM and linear SVM")
image(s, V2 / "app_svm.png", 0.4, 1.5, 5.0, 4.45)
f = Flow(s, 5.7, 1.55, 7.15)
f.p(bold("Decision function"), size=15, space=3)
f.e(r"f(\mathbf{x}) = \mathbf{w}^{T}\mathbf{x} + b, \qquad \mathrm{person\ if}\ f(\mathbf{x}) > 0, \qquad"
    r"\mathrm{margin} = \dfrac{2}{\|\mathbf{w}\|}", size=18, space=4)
f.p(math("x"), ": HOG vector (3780 values);  ", math("w"), ": one weight per value;  ", math("b"), ": bias",
    bullet=True, size=13, space=8)
f.p(bold("Soft-margin training"), " (labels yᵢ = ±1)", size=15, space=3)
f.e(r"\min_{\mathbf{w},\,b}\ \ \dfrac{1}{2}\|\mathbf{w}\|^2 + C \sum_i \max\left(0,\ 1 - y_i\, f(\mathbf{x}_i)\right)",
    size=18, space=4)
f.p("First term: wide margin; second term (hinge loss): penalty for points on the wrong side or inside the margin",
    bullet=True, size=13, space=2)
f.p("C trades margin against training errors; Dalal & Triggs use C = 0.01 with SVMLight [§6.6]", bullet=True,
    size=13, space=8)
f.p(bold("Why linear"), size=15, space=3)
f.p("One dot product per window: fast enough for dense scanning", bullet=True, size=13, space=2)
f.p("A Gaussian-kernel SVM is about 3% better at 10⁻⁴ FPPW but much slower [§6.6]", bullet=True, size=13)

s = new_slide(None, "A6 Image pyramid and sliding window")
image(s, V2 / "detection_steps.png", 0.4, 1.5, 12.45, 3.6)
f = Flow(s, 0.5, 4.55, 6.0)
f.p(bold("Pyramid level k"), " (scale step s = 1.05); stop when the image is smaller than 64×128", size=14, space=4)
f.e(r"W_k = \dfrac{W}{s^k}, \qquad H_k = \dfrac{H}{s^k}", size=18, space=4)
f.p("A box found at level k is mapped back to the image by × sᵏ", size=13)
f = Flow(s, 6.8, 4.55, 6.05)
f.p(bold("Windows per level"), " (stride d = 8 px)", size=14, space=4)
f.e(r"n_k = \left(\left\lfloor \dfrac{W_k - 64}{d} \right\rfloor + 1\right)"
    r"\left(\left\lfloor \dfrac{H_k - 128}{d} \right\rfloor + 1\right)", size=17, space=4)
f.p("Dalal & Triggs: a 320×240 scale-space image has about 4000 windows, processed in under a second [§7]",
    size=13)

s = new_slide(None, "A7 Non-maximum suppression")
image(s, V2 / "app_nms.png", 0.4, 1.5, 6.6, 4.1)
f = Flow(s, 7.2, 1.6, 5.65)
f.p(bold("Intersection over union"), size=15, space=4)
f.e(r"\mathrm{IoU}(A, B) = \dfrac{\mathrm{area}(A \cap B)}{\mathrm{area}(A \cup B)}", size=20, space=12)
f.p(bold("Greedy NMS"), size=15, space=3)
f.p("Sort the windows by score f(x)", bullet=True, size=14, space=2)
f.p("Keep the best one; delete every window with IoU above a threshold (0.4 in our demo)", bullet=True, size=14,
    space=2)
f.p("Repeat with the remaining windows", bullet=True, size=14, space=8)
f.p(muted("Dalal & Triggs run “conventional non-maximum suppression” on the output pyramid [Fig. 1]; "
          "the paper focuses on the feature itself"), size=12)

s = new_slide(None, "A8 Parameter study of the paper")
image(s, PAPER / "dalal_fig4_parameter_study.png", 0.4, 1.5, 7.6, 4.6)
caption(s, 0.5, 6.1, 7.4, "Miss rate vs false positives per window [Dalal & Triggs, 2005, Fig. 4]")
text(s, 8.2, 1.55, 4.65, 5.2, [
    B(bold("(a) Gradient scale"), ": σ = 0 best; σ = 0 → 2 drops recall from 89% to 80% at 10⁻⁴ FPPW"),
    B(bold("(b) Bins"), ": about 9 over 0–180°"),
    B(bold("(c) Normalization"), ": L2-Hys, L2, L1-sqrt all good"),
    B(bold("(d) Overlap"), ": no overlap → stride 4: +4%"),
    B(bold("(e) Window"), ": a 16-pixel margin around the person helps"),
    B(bold("(f) Kernel"), ": Gaussian SVM about +3%"),
    B(bold("Cells"), ": 6–8 pixels, about one limb width (Fig. 5)"),
    P(bold("Result: "), "more than an order of magnitude fewer false positives than the best Haar-wavelet "
      "detector [§7]", size=13),
], size=13)

s = new_slide(None, "A9 MIT and INRIA datasets")
image(s, PAPER / "dalal_fig3_det_curves.png", 0.4, 1.5, 7.4, 2.85)
caption(s, 0.5, 4.35, 7.3, "DET curves (lower = better): left MIT, right INRIA [Dalal & Triggs, 2005, Fig. 3]")
text(s, 8.0, 1.6, 4.8, 3.0, [
    P(bold("MIT pedestrians"), " [Papageorgiou, 2000]"),
    B("509 train / 200 test images, front or back views"),
    B("HOG separated it almost perfectly: nothing left to measure"),
    P(bold("INRIA", "8EBF3F"), " (new, public)"),
    B("1805 64×128 people from personal photos"),
    B("Any pose, crowds, bystanders"),
], size=14)
image(s, PAPER / "dalal_fig2_inria_samples.png", 0.4, 4.8, 12.4, 1.65)
caption(s, 0.5, 6.45, 9.0, "INRIA samples [Dalal & Triggs, 2005, Fig. 2]")

# ================================================================ drop the template's agenda and example slides 2-6
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst)[1:6]:
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)

prs.save(OUT)
print("wrote", OUT, "slides:", len(prs.slides))
