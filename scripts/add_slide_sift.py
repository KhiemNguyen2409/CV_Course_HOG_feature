"""Add slide 1.4 "SIFT keypoints for pedestrian detection" to HOG_presentation.pptx (in place).

The deck is edited by hand, so this script does not rebuild it: it archives the current file in
archive/v3_2026-12-06/, then inserts one new slide before "1.5 From edge directions to HOG".
The header group and title are copied from slide 1.3, the key-concept box style from slide 1.5.
Figure: figures/v2/sift_pedestrians.png (scripts/make_figure_sift.py).

Sources: [Dalal & Triggs, 2005] Sec. 2 (keypoint-based approaches, 1-2 orders of magnitude) and Sec. 4
(R-HOG vs SIFT); [Lowe, 2004] for SIFT itself. Keypoint counts are measured in make_figure_sift.py.

Run (cv_hog env, PowerPoint must not have the file open):
    python scripts/add_slide_sift.py
"""
import copy
import shutil
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.util import Emu

ROOT = Path(__file__).resolve().parents[1]
PPTX = ROOT / "HOG_presentation.pptx"
ARCHIVE = ROOT / "archive" / "v3_2026-12-06"
FIG = ROOT / "figures" / "v2" / "sift_pedestrians.png"
TITLE = "1.4 SIFT keypoints for pedestrian detection"
HEADER = "Google Shape;547;p14"
EMU = 914400
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
INK, BLUE = "1F1F1F", "1F4E9A"


def q(tag):
    ns, t = tag.split(":")
    return f"{{{A if ns == 'a' else P}}}{t}"


def run(text, size, bold=False, color=INK):
    r = etree.Element(q("a:r"))
    rpr = etree.SubElement(r, q("a:rPr"), lang="en-US", sz=str(size), b="1" if bold else "0", i="0", dirty="0")
    etree.SubElement(etree.SubElement(rpr, q("a:solidFill")), q("a:srgbClr"), val=color)
    etree.SubElement(r, q("a:t")).text = text
    return r


def para(runs, size, bullet=False, after=600):
    """runs: list of (text, bold) or (text, bold, color)."""
    p = etree.Element(q("a:p"))
    ppr = etree.SubElement(p, q("a:pPr"), algn="l")
    if bullet:
        ppr.set("marL", "228600"); ppr.set("indent", "-228600")
    etree.SubElement(etree.SubElement(ppr, q("a:spcAft")), q("a:spcPts"), val=str(after))
    if bullet:
        etree.SubElement(ppr, q("a:buFont"), typeface="Arial", panose="020B0604020202020204", pitchFamily="34",
                         charset="0")
        etree.SubElement(ppr, q("a:buChar"), char="•")
    for r in runs:
        p.append(run(r[0], size, r[1], r[2] if len(r) > 2 else INK))
    return p


def set_paragraphs(sp, paras):
    body = sp.find(q("p:txBody"))
    for p in body.findall(q("a:p")):
        body.remove(p)
    for p in paras:
        body.append(p)


def main():
    prs = Presentation(PPTX)
    titles = [next((sh.text_frame.text for sh in s.shapes if sh.name == "Title" and sh.has_text_frame), "")
              for s in prs.slides]
    if any(t.startswith("1.4 ") for t in titles):
        sys.exit("a slide 1.4 already exists: nothing to do")
    i15 = next(i for i, t in enumerate(titles) if t.startswith("1.5 "))
    src = next(s for s, t in zip(prs.slides, titles) if t.startswith("1.3 "))
    box_src = next(sh for sh in prs.slides[i15].shapes if sh.name.startswith("Rounded Rectangle"))

    ARCHIVE.mkdir(parents=True, exist_ok=True)
    if not (ARCHIVE / PPTX.name).exists():
        shutil.copy2(PPTX, ARCHIVE / PPTX.name)
        print("archived", ARCHIVE / PPTX.name)

    slide = prs.slides.add_slide(src.slide_layout)
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    tree = slide.shapes._spTree
    for sh in src.shapes:
        if sh.name in (HEADER, "Title"):
            tree.append(copy.deepcopy(sh._element))
    title = next(sh for sh in slide.shapes if sh.name == "Title")
    title.text_frame.paragraphs[0].runs[0].text = TITLE

    # figure (left)
    w_in = 7.35
    im = Image.open(FIG)
    h_in = w_in * im.height / im.width
    pic = slide.shapes.add_picture(str(FIG), Emu(int(0.49 * EMU)), Emu(int(1.70 * EMU)),
                                   Emu(int(w_in * EMU)), Emu(int(h_in * EMU)))
    pic.name = "sift_pedestrians"

    # text (right)
    tb = slide.shapes.add_textbox(Emu(int(7.95 * EMU)), Emu(int(1.66 * EMU)), Emu(int(4.95 * EMU)),
                                  Emu(int(3.5 * EMU)))
    tb.name = "TextBox SIFT"
    tf = tb.text_frame
    tf.word_wrap = True
    s = 1400
    set_paragraphs(tb._element, [
        para([("SIFT [Lowe, 2004]", True)], s, after=300),
        para([("Difference-of-Gaussian extrema → one 128-D descriptor per keypoint", False)],
             s, bullet=True, after=300),
        para([("Rotated to the dominant orientation, matched one by one: made for ", False),
              ("sparse wide-baseline matching", True), (" [Dalal & Triggs, 2005]", False)], s, bullet=True,
             after=900),
        para([("On pedestrians (a)", True)], s, after=300),
        para([("Keypoints follow background and clothing texture: ", False), ("92 to 810", True),
              (" per window", False)], s, bullet=True, after=300),
        para([("Number and positions change → ", False), ("no fixed-length vector", True)],
             s, bullet=True, after=300),
        para([("No position in the window → layout of head, shoulders and legs is lost", False)],
             s, bullet=True, after=0),
    ])

    # key box (bottom), style of slide 1.5
    box = copy.deepcopy(box_src._element)
    tree.append(box)
    xfrm = box.find(q("p:spPr")).find(q("a:xfrm"))
    xfrm.find(q("a:off")).set("y", str(int(5.28 * EMU)))
    xfrm.find(q("a:ext")).set("cy", str(int(1.27 * EMU)))
    set_paragraphs(box, [
        para([("Observation [Dalal & Triggs, 2005]", True, BLUE)], 1500, after=600),
        para([("Keypoint-based approaches: false positive rates ", False),
              ("at least 1–2 orders of magnitude higher", True),
              (" than a dense grid (informal experiments), because no keypoint detector finds human body "
               "structures reliably.", False)], 1600, after=400),
        para([("⇾ HOG: no keypoint detector, every cell of a dense grid, at a fixed place in the window", True)],
             1600, after=0),
    ])
    box.find(q("p:nvSpPr")).find(q("p:cNvPr")).set("name", "Rounded Rectangle Observation")

    # unique shape ids on the new slide
    for n, c in enumerate(tree.iter(q("p:cNvPr")), start=2):
        c.set("id", str(n))

    # move the new slide before 1.5
    lst = prs.slides._sldIdLst
    el = lst[-1]
    lst.remove(el)
    lst.insert(i15, el)
    prs.save(PPTX)
    print(f"inserted '{TITLE}' as slide {i15 + 1}; figure {w_in:.2f} x {h_in:.2f} in")


if __name__ == "__main__":
    main()
