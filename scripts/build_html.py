"""Build the interactive HTML deck (html/deck/) from the final PowerPoint deck.

How it works
  * Slides are found by their titles ("3.5 ...", "References"), not by number.
  * The talk slides (all before "References") of HOG_presentation.pptx are rendered by PowerPoint itself (COM, Slide.Export), so the HTML
    looks exactly like the PPTX. On the live slides the static figures are removed first; the browser draws
    live widgets in their place, at the positions read from the PPTX (so moving a picture in PowerPoint moves
    the widget too).
  * Live slides: 2.1 (drag the orange row), 3.2 (pick cell / pixel), 3.3 (pick pixel, vector sum),
    3.4 (pick pixel, play all 64 votes), 3.5 (pick block, contrast factor k or gamma), 3.6 (pick 3 blocks on the
    window or in the 3780-D vector), plus a demo slide (HOG explorer + pedestrian detector with OpenCV's
    INRIA-trained linear SVM, re-implemented in JavaScript).
  * HTML_EXTRA: HTML-only changes made on the temporary copies (empty now). HOG_presentation.pptx itself is
    never modified.
  * GIF pictures on the talk slides play in the browser: PowerPoint only exports their first frame, so each
    GIF is copied to html/deck/media/ and laid over the slide at its PPTX position (gif_overlays()).
  * The section tabs at the top of each slide link to the first slide of their section (DATA.nav).
  * Data (window, profile crop, colormaps, SVM weights, demo photos) is written to html/deck/data.js, so
    index.html works offline from the file system (no server, no fetch).

Run (cv_hog env, PowerPoint installed):
    python scripts/build_html.py            # full build
    python scripts/build_html.py --no-render  # reuse the slide renders, rebuild data + html only
Sources of the page: html/src/ (index.html, deck.css, deck.js, hog_core.js, live.js, demo.js).
"""
import argparse
import base64
import glob
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pptx import Presentation
import matplotlib
from matplotlib import colormaps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as MF  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PPTX = ROOT / "HOG_presentation.pptx"
SRC = ROOT / "html" / "src"
OUT = ROOT / "html" / "deck"
# Slides are found by their title, so slides added or moved in PowerPoint need no change here:
# the talk is every slide before "References"; the References slide is reused (header kept, body removed)
# as the demo background. Set by locate() from the PPTX.
N_SLIDES = DEMO_SLIDE = None
NUM = {}                 # title prefix ("3.5", "References") -> slide number (1-based)
DEMO_TITLE = "Demo: HOG explorer and pedestrian detection"
EMU = 914400
PX = 144                 # stage pixels per inch (13.333 x 7.5 in -> 1920 x 1080)
RENDER_W, RENDER_H = 2880, 1620

# Shapes replaced by live widgets: slide title prefix -> list of (key, shape name, approx. top in inches).
# Their stage rectangles go to DATA.rects as "<live name>.<key>", e.g. R['block.note'] in live.js.
LIVE = {
    "2.1": [("profile", "intensity_profile", 1.55)],
    "3.2": [("zoom", "grad_zoom", 1.50), ("eqx", "Equation", 5.46), ("eqy", "Equation", 5.81)],
    "3.3": [("mp", "grad_magphase", 1.50), ("eqm", "Equation", 5.29), ("eqt", "Equation", 5.79),
            ("arrows", "grad_arrows_cell", 4.69)],
    "3.4": [("vote", "vote_pixels", 1.50), ("thumb", "vote_pixels", 1.79), ("eqb", "Equation", 5.62),
            ("eqr", "Equation", 5.94), ("glyph", "glyph_build", 6.21)],
    "3.5": [("grid", "block_grid", 1.50), ("contrast", "block_contrast", 1.50), ("note", "TextBox 579", 6.21)],
    "3.6": [("vec", "hog_vector", 1.53), ("brace", "Left Brace 4", 0.60),
            ("arrow", "Straight Arrow Connector 7", 3.68)],
}
LIVE_NAME = {"2.1": "profile", "3.2": "zoom", "3.3": "magphase", "3.4": "vote", "3.5": "block", "3.6": "vector"}
HEADER = "Google Shape;547;p14"   # the section tabs at the top of every content slide

# HTML-only additions (applied to the temporary copies, never to HOG_presentation.pptx):
# title prefix -> (picture, left, top, height in inches; centred when left is None), shift of the other shapes.
# Example: {"1.5": {"picture": (ROOT / "figures" / "paper" / "dalal_title.png", None, 1.68, 0.92),
#                   "shift": 0.75, "keep": {"Title", HEADER}}}  -- no longer needed: the PPTX now has the title block.
HTML_EXTRA = {}
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def header_nav(prs):
    """Stage rectangles of the 5 section tabs + the first slide of each section (from the '<k>.1' titles)."""
    def xf(g):
        x = g._element.grpSpPr.find(A_NS + "xfrm")
        v = lambda tag, a: int(x.find(A_NS + tag).get(a))
        return v("off", "x"), v("off", "y"), v("ext", "cx"), v("ext", "cy"), v("chOff", "x"), v("chOff", "y"), \
            v("chExt", "cx"), v("chExt", "cy")
    # first slide that carries the header group (slides without it, e.g. the title or a disclaimer, are skipped)
    head = next(sh for slide in prs.slides for sh in slide.shapes if sh.name == HEADER)
    ox, oy, ex, ey, cx0, cy0, cex, cey = xf(head)
    sx, sy = ex / cex, ey / cey
    tabs = []
    for sub in head.shapes:
        if sub.shape_type != 6:
            continue
        x, y, w, h = xf(sub)[:4]
        label = " ".join(t.text_frame.text.replace("\n", " ") for t in sub.shapes if t.has_text_frame
                         and not t.text_frame.text.strip().isdigit()).strip()
        tabs.append([(ox + (x - cx0) * sx) / EMU * PX, (oy + (y - cy0) * sy) / EMU * PX,
                     w * sx / EMU * PX, h * sy / EMU * PX, label])
    tabs.sort(key=lambda t: t[0])
    for a, b in zip(tabs, tabs[1:]):      # tabs overlap a little: the next tab wins
        a[2] = min(a[2], b[0] - a[0])
    starts = []
    for k in range(1, len(tabs) + 1):
        for i, s in enumerate(prs.slides, 1):
            title = next((sh.text_frame.text for sh in s.shapes if sh.name == "Title" and sh.has_text_frame), "")
            if title.startswith(f"{k}."):
                starts.append(i)
                break
    return [{"r": [round(v, 1) for v in t[:4]], "label": t[4], "slide": s} for t, s in zip(tabs, starts)]


def title_of(slide):
    return next((sh.text_frame.text for sh in slide.shapes if sh.name == "Title" and sh.has_text_frame), "").strip()


def locate(prs):
    """Slide numbers from the titles: NUM, N_SLIDES (talk) and DEMO_SLIDE (the References slide)."""
    global N_SLIDES, DEMO_SLIDE
    NUM.clear()
    for i, s in enumerate(prs.slides, 1):
        words = title_of(s).split()
        if words and words[0] not in NUM:
            NUM[words[0]] = i
    missing = [k for k in [*LIVE, *HTML_EXTRA, "References"] if k not in NUM]
    if missing:
        sys.exit(f"slides not found by title: {missing}")
    DEMO_SLIDE = NUM["References"]
    N_SLIDES = DEMO_SLIDE - 1
    print("talk slides 1-%d, demo on slide %d (References); live: %s" %
          (N_SLIDES, DEMO_SLIDE, {k: NUM[k] for k in LIVE}))


def find_shape(slide, name, top):
    best = None
    for sh in slide.shapes:
        if sh.name == name and sh.top is not None:
            d = abs(sh.top / EMU - top)
            if best is None or d < best[0]:
                best = (d, sh)
    if best is None or best[0] > 0.6:
        sys.exit(f"shape {name!r} near y={top} not found on a live slide: update LIVE in build_html.py")
    return best[1]


def rect(sh):
    return [round(sh.left / EMU * PX, 1), round(sh.top / EMU * PX, 1),
            round(sh.width / EMU * PX, 1), round(sh.height / EMU * PX, 1)]


def html_extra(prs):
    """Add the HTML-only pictures of HTML_EXTRA and move the other body shapes of those slides down."""
    for t, ex in HTML_EXTRA.items():
        slide = prs.slides[NUM[t] - 1]
        for sh in slide.shapes:
            if sh.name not in ex["keep"]:
                sh.top = int(sh.top + ex["shift"] * EMU)
        # ink highlights sit in mc:AlternateContent (not listed by python-pptx): move every offset inside them
        for alt in slide.shapes._spTree:
            if alt.tag.endswith("}AlternateContent"):
                for off in alt.iter("{*}off"):
                    off.set("y", str(int(off.get("y")) + int(ex["shift"] * EMU)))
        path, left, top, h = ex["picture"]
        w = h * Image.open(path).width / Image.open(path).height
        if left is None:
            left = (prs.slide_width / EMU - w) / 2
        slide.shapes.add_picture(str(path), int(left * EMU), int(top * EMU), int(w * EMU), int(h * EMU))
    return prs


def prepare_pptx(tmp):
    """Copy of the deck without the live figures; the References slide turned into the empty demo slide."""
    prs = html_extra(Presentation(PPTX))
    rects = {}
    for t, items in LIVE.items():
        slide = prs.slides[NUM[t] - 1]
        found = [(key, find_shape(slide, name, top)) for key, name, top in items]
        for key, sh in found:
            rects[f"{LIVE_NAME[t]}.{key}"] = rect(sh)
        for _, sh in found:
            sh._element.getparent().remove(sh._element)
    demo = prs.slides[DEMO_SLIDE - 1]
    for sh in list(demo.shapes):
        if sh.name == "Title":
            r = sh.text_frame.paragraphs[0].runs
            r[0].text = DEMO_TITLE
            for extra in r[1:]:
                extra.text = ""
        elif sh.shape_type != 6:  # keep the section header group
            sh._element.getparent().remove(sh._element)
    path = Path(tmp) / "live.pptx"
    prs.save(path)
    return path, rects


def export(pptx_path, folder, slides, w, h):
    import win32com.client
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(str(pptx_path), True, False, False)
    try:
        for i in slides:
            pres.Slides.Item(i).Export(str(Path(folder) / f"s{i:02d}.png"), "PNG", w, h)
    finally:
        pres.Close()


def render(rects_out):
    tmp = Path(tempfile.mkdtemp(prefix="hoghtml_"))
    live, rects = prepare_pptx(tmp)
    rects_out.update(rects)
    (tmp / "bg").mkdir(); (tmp / "full").mkdir()
    html_extra(Presentation(PPTX)).save(tmp / "full.pptx")
    slides = list(range(1, N_SLIDES + 1))
    export(live, tmp / "bg", slides + [DEMO_SLIDE], RENDER_W, RENDER_H)
    export(tmp / "full.pptx", tmp / "full", slides, 960, 540)
    (OUT / "bg").mkdir(parents=True, exist_ok=True)
    (OUT / "thumbs").mkdir(parents=True, exist_ok=True)
    for i in slides + [DEMO_SLIDE]:
        im = Image.open(tmp / "bg" / f"s{i:02d}.png").convert("RGB")
        im.save(OUT / "bg" / f"s{i:02d}.webp", "WEBP", quality=93, method=6)
    for i in slides:
        Image.open(tmp / "full" / f"s{i:02d}.png").convert("RGB").resize((480, 270), Image.LANCZOS) \
            .save(OUT / "thumbs" / f"s{i:02d}.webp", "WEBP", quality=88)
    Image.open(tmp / "bg" / f"s{DEMO_SLIDE:02d}.png").convert("RGB").resize((480, 270), Image.LANCZOS) \
        .save(OUT / "thumbs" / f"s{DEMO_SLIDE:02d}.webp", "WEBP", quality=88)
    shutil.rmtree(tmp, ignore_errors=True)
    json.dump(rects_out, open(OUT / "rects.json", "w"), indent=1)


# ------------------------------------------------------------------ data
def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def lut(name):
    cm = colormaps[name]
    return ["#%02x%02x%02x" % tuple(int(round(255 * c)) for c in cm(i / 255)[:3]) for i in range(256)]


def jpeg_data_url(bgr, q=90):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def build_data():
    bgr = cv2.imread(str(ROOT / "Dataset" / "001119.jpg"))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    x, y, w, h = MF.PERSON_BOX
    window = cv2.resize(rgb[y:y + h, x:x + w], (64, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(window, cv2.COLOR_RGB2GRAY)

    # slide 2.1: the same crop as make_figures.py (row through the person, +-90 rows, x - 60 .. x + w + 60)
    row = y + int(0.55 * h)
    x0, x1 = x - 60, x + w + 60
    pr0, pr1 = row - 90, row + 90
    prof = gray_full[pr0:pr1, x0:x1].astype(int)
    d = np.zeros_like(prof)
    d[:, 1:-1] = prof[:, 2:] - prof[:, :-2]

    # references for checking the JavaScript (cell histogram, OpenCV descriptor of the window)
    gx, gy, mag, ang = MF.gradients(gray)
    hist = MF.cell_histograms(mag, ang)
    hogd = cv2.HOGDescriptor()
    svm = np.ravel(cv2.HOGDescriptor_getDefaultPeopleDetector()).astype(np.float64)
    wbgr = cv2.cvtColor(window, cv2.COLOR_RGB2BGR)
    desc = hogd.compute(wbgr).ravel()

    # demo photos: our campus photos (+ any photo dropped into images/campus/)
    photos = [ROOT / "Dataset" / "001119.jpg", ROOT / "Dataset" / "001358.jpg"]
    photos += sorted(Path(p) for p in glob.glob(str(ROOT / "images" / "campus" / "*"))
                     if p.lower().endswith((".jpg", ".jpeg", ".png")))
    demo = []
    for p in photos:
        im = cv2.imread(str(p))
        if im is None:
            continue
        s = min(1.0, 1280 / max(im.shape[:2]))
        if s < 1:
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        demo.append({"name": p.stem, "src": jpeg_data_url(im)})

    # detector reference on the first demo photo as the browser will see it (decoded from the same JPEG)
    ref_img = cv2.imdecode(np.frombuffer(base64.b64decode(demo[0]["src"].split(",")[1]), np.uint8), 1)
    hogd.setSVMDetector(svm.astype(np.float32))
    rects, wts = hogd.detectMultiScale(ref_img, winStride=(8, 8), padding=(16, 16), scale=1.05, groupThreshold=0)
    wts = np.ravel(wts)
    keep = np.array(cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], wts.tolist(), 0.3, 0.4)).ravel() \
        if len(rects) else []

    data = {
        "window": {"w": 64, "h": 128, "rgb": b64(window), "gray": b64(gray)},
        "cell": {"cy": 3, "cx": 3, "pix": [6, 2]},
        "profile": {"w": x1 - x0, "h": pr1 - pr0, "x0": int(x0), "y0": int(pr0), "row": 90,
                    "rgb": b64(rgb[pr0:pr1, x0:x1]), "gray": b64(gray_full[pr0:pr1, x0:x1]),
                    "dlim": int(np.percentile(np.abs(d[:, 1:-1]), 99.7))},
        "cmap": {"RdBu_r": lut("RdBu_r"), "twilight": lut("twilight"), "Greys": lut("Greys")},
        "svm": [round(float(v), 7) for v in svm],
        "ref": {
            "hist33": np.round(hist[3, 3], 4).tolist(),
            "gx_pix": float(gx[3 * 8 + 6, 3 * 8 + 2]), "gy_pix": float(gy[3 * 8 + 6, 3 * 8 + 2]),
            "ocv_desc_head": np.round(desc[:72], 5).tolist(),
            "ocv_score": float(desc @ svm[:-1] + svm[-1]),
            "det_img": demo[0]["name"],
            "det_raw": int(len(rects)),
            "det_keep": [[int(v) for v in rects[i]] + [round(float(wts[i]), 4)] for i in keep],
        },
    }
    print("reference: window score %.4f, %d raw windows, %d after NMS" %
          (data["ref"]["ocv_score"], len(rects), len(keep)))
    return data, demo


def gif_overlays(prs):
    """Animated GIFs of the talk slides: copy each to OUT/media and return {slide number: [html, ...]}."""
    media = OUT / "media"
    shutil.rmtree(media, ignore_errors=True)
    out = {}
    for i, slide in enumerate(prs.slides, 1):
        if i > N_SLIDES:
            break
        for sh in slide.shapes:
            if sh.shape_type != 13 or sh.image.content_type != "image/gif":
                continue
            media.mkdir(parents=True, exist_ok=True)
            name = f"s{i:02d}_{sh.shape_id}.gif"
            (media / name).write_bytes(sh.image.blob)
            x, y, w, h = rect(sh)
            # picture crop (fractions of the image): scale the image up inside a clipping box
            cl, ct, cr, cb = sh.crop_left, sh.crop_top, sh.crop_right, sh.crop_bottom
            iw, ih = w / (1 - cl - cr), h / (1 - ct - cb)
            out.setdefault(i, []).append(
                f'<div class="gif" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px">'
                f'<img src="media/{name}" alt="" draggable="false" style="left:{-cl * iw:.1f}px;'
                f'top:{-ct * ih:.1f}px;width:{iw:.1f}px;height:{ih:.1f}px"></div>')
    print("GIFs:", {k: len(v) for k, v in out.items()})
    return out


def build_html(rects):
    OUT.mkdir(parents=True, exist_ok=True)
    data, demo = build_data()
    data["rects"] = rects
    data["slides"] = N_SLIDES
    data["nav"] = header_nav(Presentation(PPTX))
    print("section tabs:", [(t["label"], t["slide"]) for t in data["nav"]])
    (OUT / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
                                 encoding="utf-8")
    (OUT / "demo_images.js").write_text("window.DEMO_IMAGES = " + json.dumps(demo) + ";\n", encoding="utf-8")
    for f in ["deck.css", "deck.js", "hog_core.js", "live.js", "demo.js"]:
        shutil.copy(SRC / f, OUT / f)
    # STIX (the font of the PPTX equations, shipped with matplotlib, SIL OFL) embedded as data URLs:
    # browsers refuse font files next to a page opened from file://
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    faces = []
    for f, style in [("STIXGeneral.ttf", "normal"), ("STIXGeneralItalic.ttf", "italic")]:
        data = base64.b64encode((fonts / f).read_bytes()).decode()
        faces.append(f'@font-face {{ font-family: "STIX"; font-style: {style}; '
                     f'src: url(data:font/ttf;base64,{data}) format("truetype"); }}')
    (OUT / "fonts.css").write_text("\n".join(faces) + "\n", encoding="utf-8")
    shutil.rmtree(OUT / "fonts", ignore_errors=True)
    page = (SRC / "index.html").read_text(encoding="utf-8")
    sections = []
    live_at = {NUM[t]: name for t, name in LIVE_NAME.items()}
    live_at[DEMO_SLIDE] = "demo"
    gifs = gif_overlays(Presentation(PPTX))
    for i in list(range(1, N_SLIDES + 1)) + [DEMO_SLIDE]:
        live = live_at.get(i, "")
        n = i if i <= N_SLIDES else N_SLIDES + 1
        head = ' data-head="1"' if i > 1 else ''
        sections.append(f'<section class="slide" data-n="{n}" data-live="{live}"{head}>'
                        f'<img class="bg" src="bg/s{i:02d}.webp" alt="Slide {n}" draggable="false">'
                        + "".join(gifs.get(i, [])) +
                        f'<div class="layer"></div></section>')
    page = page.replace("<!--SLIDES-->", "\n".join(sections))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("wrote", OUT / "index.html")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true", help="reuse bg/ and rects.json from the last build")
    args = ap.parse_args()
    locate(Presentation(PPTX))
    rects = {}
    if args.no_render and (OUT / "rects.json").exists():
        rects = json.load(open(OUT / "rects.json"))
    else:
        render(rects)
    build_html(rects)


if __name__ == "__main__":
    main()
