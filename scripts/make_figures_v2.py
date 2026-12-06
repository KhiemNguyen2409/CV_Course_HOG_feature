"""Figures for outline v2 (see CLAUDE.md). Reuses the helpers and the 64x128 window of make_figures.py.

Run with the cv_hog env (after make_figures.py):
    python scripts/make_figures_v2.py
Output: figures/v2/*.png

Everything is computed from our campus photos (Dataset/001119.jpg, Dataset/001358.jpg), INRIA Person crops
(Dataset/inria-person) or skimage's public-domain astronaut image. Panels marked "schematic" use made-up points
and carry no numbers.
"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as MF  # noqa: E402  (sets the matplotlib style)
from make_figures import gradients, cell_histograms, l2hys, ACCENT, HILITE  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch  # noqa: E402
from skimage import data as skdata  # noqa: E402
from skimage.feature import hog  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "v2"
OUT.mkdir(parents=True, exist_ok=True)
INRIA = ROOT / "Dataset" / "inria-person" / "data_ped"
BLUE, RED, GREY = "#2F5FB3", "#C62828", "#8C8C8C"
CY, CX = 3, 3                                  # the cell used on every step-by-step slide
PIX = (6, 2)                                   # the "blue pixel" inside that cell (row, col)
CENTRES = (np.arange(9) + 0.5) * 20
RNG = np.random.default_rng(7)


def save(fig, name, **kw):
    fig.savefig(OUT / name, **kw)
    plt.close(fig)
    print("wrote", OUT / name)


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def load():
    bgr = cv2.imread(str(ROOT / "Dataset" / "001119.jpg"))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x, y, w, h = MF.PERSON_BOX
    window = cv2.resize(rgb[y:y + h, x:x + w], (64, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(window, cv2.COLOR_RGB2GRAY)
    return bgr, rgb, window, gray


def number_grid(ax, vals, title, cmap=None, vlim=None, fmt="{:d}", fs=10, circle=None, bg=None):
    """8x8 grid of numbers, optional coloured background."""
    n = vals.shape[0]
    if cmap is not None:
        ax.imshow(bg if bg is not None else vals, cmap=cmap, vmin=-vlim if vlim else None, vmax=vlim,
                  extent=(-0.5, n - 0.5, n - 0.5, -0.5), alpha=0.55)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.set_aspect("equal")
    for i in range(n + 1):
        ax.plot([i - 0.5, i - 0.5], [-0.5, n - 0.5], color="#C5CBD5", lw=0.7)
        ax.plot([-0.5, n - 0.5], [i - 0.5, i - 0.5], color="#C5CBD5", lw=0.7)
    for r in range(n):
        for c in range(n):
            ax.text(c, r, fmt.format(vals[r, c]), ha="center", va="center", fontsize=fs, color="#1F1F1F")
    if circle:
        for (r, c), col in circle:
            ax.add_patch(Circle((c, r), 0.47, fill=False, ec=col, lw=2.2, zorder=5))
    ax.set_title(title, fontsize=13, fontweight="bold")
    off(ax)


# ------------------------------------------------------------------ part 1
def feature_examples(rgb, window, gray):
    x, y, w, h = MF.PERSON_BOX
    fig, axes = plt.subplots(1, 4, figsize=(13, 5.2))
    ax = axes[0]
    ax.imshow(gray, cmap="gray"); off(ax)
    ax.set_title("Raw pixels\n64 × 128 = 8192 values", fontsize=13)
    # Haar-like: two-rectangle feature over the shoulder edge, three-rectangle over the legs
    ax = axes[1]
    ax.imshow(gray, cmap="gray"); off(ax)
    feats = [((14, 22, 18, 10), (32, 22, 18, 10)), ((18, 80, 10, 30), (28, 80, 10, 30))]
    vals = []
    for (lx, ly, lw, lh), (dx, dy, dw, dh) in feats:
        ax.add_patch(Rectangle((lx - .5, ly - .5), lw, lh, fc="white", ec="black", alpha=.75))
        ax.add_patch(Rectangle((dx - .5, dy - .5), dw, dh, fc="black", ec="black", alpha=.75))
        g = gray.astype(int)
        vals.append(g[ly:ly + lh, lx:lx + lw].sum() - g[dy:dy + dh, dx:dx + dw].sum())
    ax.set_title("Haar-like features\nf = Σ(white) − Σ(black)", fontsize=13)
    ax.text(32, 126, f"f₁ = {vals[0]},  f₂ = {vals[1]}", ha="center", va="bottom", fontsize=10,
            color="white", bbox=dict(fc="black", alpha=.55, ec="none"))
    # SIFT on a larger crop of the same person
    ax = axes[2]
    m = 30
    crop = rgb[y - m:y + h + m, x - m:x + w + m]
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    kps = cv2.SIFT_create(nfeatures=25).detect(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), None)
    vis = cv2.drawKeypoints(crop, kps, None, color=(227, 108, 10), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    ax.imshow(vis); off(ax)
    ax.set_title(f"SIFT keypoints [Lowe, 2004]\n{len(kps)} keypoints × 128 values", fontsize=13)
    ax = axes[3]
    feat, glyph = hog(window, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                      block_norm="L2-Hys", visualize=True, channel_axis=-1)
    ax.imshow(glyph, cmap="gray", vmax=np.percentile(glyph, 99.5)); off(ax)
    ax.set_title(f"HOG [Dalal & Triggs, 2005]\n{feat.size} values, dense grid", fontsize=13)
    save(fig, "feature_examples.png")


def feature_space():
    """Schematic: two classes in a 2-D feature space and a linear decision boundary."""
    fig, ax = plt.subplots(figsize=(5, 4.2))
    wv, b = np.array([1.0, 1.0]) / np.sqrt(2), -3.6
    def sample(n, side):
        pts = []
        while len(pts) < n:
            p = RNG.uniform(0, 7, 2)
            d = wv @ p + b
            if side * d > 0.6:
                pts.append(p)
        return np.array(pts)
    pos, neg = sample(22, +1), sample(22, -1)
    ax.scatter(*pos.T, s=46, c=HILITE, label="person", zorder=3)
    ax.scatter(*neg.T, s=46, marker="x", c=GREY, label="non-person", zorder=3)
    xs = np.linspace(0, 7, 2)
    ax.plot(xs, (-b - wv[0] * xs) / wv[1], color=ACCENT, lw=2.2)
    ax.text(0.25, 5.05, "wᵀx + b = 0", color=ACCENT, fontsize=13, rotation=-45)
    ax.annotate("", xy=(4.3, 4.3), xytext=(2.55, 2.55),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=2))
    ax.text(3.75, 3.2, "w", color=ACCENT, fontsize=14, fontweight="bold")
    ax.set_xlim(0, 7); ax.set_ylim(0, 7)
    ax.set_xlabel("feature x₁"); ax.set_ylabel("feature x₂")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=11, frameon=False)
    ax.set_title("Classifier in feature space (schematic)", fontsize=13)
    save(fig, "feature_space.png")


def viola_jones(bgr2):
    img = skdata.astronaut()
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face.detectMultiScale(g, 1.1, 5, minSize=(60, 60))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 0.75, 1.75]})
    ax = axes[0]
    ax.imshow(img); off(ax)
    for (fx, fy, fw, fh) in faces:
        ax.add_patch(Rectangle((fx, fy), fw, fh, fill=False, ec=HILITE, lw=3))
    ax.set_title("Viola–Jones face detector\n(OpenCV Haar cascade)", fontsize=13)
    ax = axes[1]
    fx, fy, fw, fh = faces[0]
    fc = img[fy:fy + fh, fx:fx + fw]
    ax.imshow(fc); off(ax)
    # classic 2-rectangle feature: dark eye band above bright cheeks
    ax.add_patch(Rectangle((0.12 * fw, 0.28 * fh), 0.76 * fw, 0.16 * fh, fc="black", alpha=.6, ec="black"))
    ax.add_patch(Rectangle((0.12 * fw, 0.44 * fh), 0.76 * fw, 0.16 * fh, fc="white", alpha=.6, ec="black"))
    ax.set_title("Eyes darker than cheeks:\none Haar feature", fontsize=13)
    ax = axes[2]
    rgb2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)
    body = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_fullbody.xml")
    bodies = body.detectMultiScale(cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY), 1.05, 3)
    ax.imshow(rgb2); off(ax)
    for (bx, by, bw, bh) in bodies:
        ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec=HILITE, lw=2.5))
    ax.set_title("Same idea for people: OpenCV full-body Haar cascade\non our campus photo" + (": no person detected" if len(bodies) == 0 else f": {len(bodies)} boxes"), fontsize=13)
    print("VJ: faces", len(faces), "bodies", len(bodies))
    save(fig, "viola_jones.png")


def _arrow(ax, p, q, color="black", lw=1.3, ms=16, z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=z))


def vj_cascade():
    """Schematic of the attentional cascade (after Viola & Jones, 2001, Fig. 4)."""
    from matplotlib.patches import Ellipse
    with plt.rc_context({"font.family": "Arial"}):
        fig, ax = plt.subplots(figsize=(6.9, 4.2))
        ax.set_xlim(0, 13.8); ax.set_ylim(0, 8.4); ax.set_aspect("equal"); ax.axis("off")
        ell = dict(fill=False, ec="black", lw=1.1)
        ax.add_patch(Ellipse((2.6, 7.35), 4.9, 1.75, **ell))
        ax.text(2.6, 7.35, "All Sub−windows", ha="center", va="center", style="italic", fontsize=15)
        xs, y, r = [2.8, 5.55, 8.3], 4.0, 0.68
        for i, x in enumerate(xs):
            ax.add_patch(Circle((x, y), r, **ell))
            ax.text(x, y, str(i + 1), ha="center", va="center", family="Times New Roman", fontsize=16)
            _arrow(ax, (x, y - r), (x, 2.05))
            ax.text(x + 0.18, 2.75, "F", fontsize=22, weight="bold", va="center")
            x2 = xs[i + 1] - r if i < 2 else 10.45
            _arrow(ax, (x + r, y), (x2, y))
            ax.text((x + r + x2) / 2 - 0.25, y + 0.62, "T", fontsize=22, weight="bold", va="center")
        _arrow(ax, (2.4, 6.47), (2.68, y + r))
        ax.add_patch(Ellipse((12.1, 4.05), 3.3, 1.95, **ell))
        ax.text(12.1, 4.05, "Further\nProcessing", ha="center", va="center", style="italic", fontsize=15)
        ax.add_patch(Ellipse((7.0, 1.0), 8.8, 1.85, **ell))
        ax.text(7.0, 1.0, "Reject Sub−window", ha="center", va="center", style="italic", fontsize=15)
        save(fig, "vj_cascade.png", bbox_inches="tight", pad_inches=0.05, dpi=250)


def vj_adaboost():
    """Schematic of AdaBoost: K weak linear classifiers + weighted vote = non-linear classifier (made-up points)."""
    lav, pink = np.array([217, 211, 240]) / 255, np.array([248, 200, 220]) / 255
    V = np.array([[0.14, 0.52], [0.72, 0.30], [0.56, 0.93]])          # triangle of the three weak lines
    cen = V.mean(0)
    lines = [(V[0], V[1]), (V[1], V[2]), (V[2], V[0])]

    def side(P, a, b):                                                # +1 on the centroid side of line ab
        s = lambda Q: np.sign((b[0] - a[0]) * (Q[..., 1] - a[1]) - (b[1] - a[1]) * (Q[..., 0] - a[0]))
        return s(P) * s(cen)

    def dist(P, a, b):
        d = b - a
        return np.abs(d[0] * (P[..., 1] - a[1]) - d[1] * (P[..., 0] - a[0])) / np.hypot(*d)

    rng = np.random.default_rng(3)
    blue, red = [], []
    while len(blue) < 14:                                             # inside all three half-planes
        p = rng.uniform(0.05, 0.95, 2)
        if all(side(p, a, b) > 0 and dist(p, a, b) > 0.05 for a, b in lines):
            blue.append(p)
    while len(red) < 20:                                              # outside at least one of them
        p = rng.uniform(0.05, 0.95, 2)
        if min(side(p, a, b) for a, b in lines) < 0 and min(dist(p, a, b) for a, b in lines) > 0.05:
            red.append(p)
    blue, red = np.array(blue), np.array(red)
    g = np.linspace(0, 1, 300)
    GX, GYg = np.meshgrid(g, g)
    P = np.stack([GX, GYg], -1)

    def panel(ax, x0, y0, w, h, mask, ms=1.0, segs=(), thick=None):
        img = np.where(mask[..., None], lav, pink)
        ax.imshow(img, extent=(x0, x0 + w, y0, y0 + h), origin="lower", zorder=1)
        for a, b in segs:                                             # line clipped to the panel
            d = b - a
            t = np.linspace(-3, 3, 2000)
            L = a + t[:, None] * d
            L = L[(L[:, 0] >= 0) & (L[:, 0] <= 1) & (L[:, 1] >= 0) & (L[:, 1] <= 1)]
            ax.plot(x0 + L[:, 0] * w, y0 + L[:, 1] * h, color="black", lw=1.4 * ms, zorder=2)
        if thick is not None:
            ax.contour(np.linspace(x0, x0 + w, 300), np.linspace(y0, y0 + h, 300), thick.astype(float),
                       levels=[0.5], colors="black", linewidths=3.2, zorder=3)
        ax.scatter(x0 + blue[:, 0] * w, y0 + blue[:, 1] * h, marker="x", color="#2B3FD6", s=22 * ms,
                   lw=1.6 * ms, zorder=4)
        ax.scatter(x0 + red[:, 0] * w, y0 + red[:, 1] * h, marker="o", color="#E53935", s=14 * ms, zorder=4)
        ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color="black", lw=1.2, zorder=4)

    with plt.rc_context({"font.family": "Arial"}):
        fig, ax = plt.subplots(figsize=(9.4, 5.2))
        ax.set_xlim(0, 17.2); ax.set_ylim(0, 9.5); ax.set_aspect("equal"); ax.axis("off")
        GRY = "#9A9A9A"
        # classifier frame and trainer
        ax.add_patch(Rectangle((0.15, 0.15), 10.35, 7.75, fill=False, ec="black", lw=2.8, zorder=5))
        ax.text(10.3, 0.4, "Classifier", ha="right", va="bottom", fontsize=17, weight="bold", zorder=6)
        ax.add_patch(Rectangle((3.4, 8.35), 3.7, 0.95, fc="white", ec=GRY, lw=2.8, zorder=5))
        ax.text(5.25, 8.82, "Trainer", ha="center", va="center", fontsize=19, weight="bold", color=GRY, zorder=6)
        # weak classifiers with their decision half-planes
        ys = [6.55, 4.05, 1.25]
        names = ["weak classifier 1", "weak classifier 2", "weak classifier K"]
        for k, (yc, nm) in enumerate(zip(ys, names)):
            a, b = lines[k]
            panel(ax, 0.45, yc - 1.1, 2.75, 2.2, side(P, a, b) > 0, ms=0.8, segs=[(a, b)])
            ax.add_patch(Rectangle((3.45, yc - 0.45), 3.85, 0.9, fc="white", ec="black", lw=1.6, zorder=5))
            ax.text(5.37, yc, nm, ha="center", va="center", fontsize=12.5, weight="bold", zorder=6)
        # trainer -> weak classifiers (grey, behind the boxes)
        for xg, yt in [(4.2, ys[0] + 0.45), (5.4, ys[1] + 0.45), (6.6, ys[2] + 0.45)]:
            _arrow(ax, (xg, 8.35), (xg, yt), color=GRY, lw=2.2, ms=18, z=4)
        ax.scatter([5.0] * 3, [2.25, 2.6, 2.95], s=22, color="#707070", zorder=6)
        # weighted voter
        ax.add_patch(Rectangle((7.95, 3.5), 2.3, 1.15, fc="white", ec="black", lw=1.6, zorder=5))
        ax.text(9.1, 4.075, "Weighted\nVoter", ha="center", va="center", fontsize=12.5, weight="bold", zorder=6,
                linespacing=1.05)
        for yc, tgt in zip(ys, [(8.35, 4.65), (7.95, 4.1), (8.35, 3.5)]):
            _arrow(ax, (7.3, yc), tgt, lw=2.4, ms=20, z=6)
        # output and feedback to the trainer
        _arrow(ax, (10.25, 4.075), (11.25, 4.075), lw=2.4, ms=20, z=6)
        ax.plot([10.75, 10.75, 7.1], [4.075, 8.82, 8.82], color=GRY, lw=2.2, zorder=4)
        _arrow(ax, (7.6, 8.82), (7.12, 8.82), color=GRY, lw=2.2, ms=18, z=4)
        # final non-linear classifier: weighted vote, "yes" only where all weak classifiers agree
        vote = np.all([side(P, a, b) > 0 for a, b in lines], axis=0)
        panel(ax, 11.85, 1.45, 5.15, 4.85, vote, ms=1.25, segs=lines, thick=vote)
        ax.text(14.4, 6.65, "Non-linear classifier", ha="center", fontsize=15, weight="bold")
        ax.text(14.4, 1.0, "Feature 1", ha="center", va="center", fontsize=13, weight="bold")
        ax.text(11.5, 3.9, "Feature 2", ha="center", va="center", fontsize=13, weight="bold", rotation=90)
        save(fig, "vj_adaboost.png", bbox_inches="tight", pad_inches=0.05, dpi=250)


# ------------------------------------------------------------------ part 2
def histogram_basics(A, M):
    a, m = A.ravel(), M.ravel()
    k = (a // 20).astype(int)
    count = np.bincount(k, minlength=9)
    weighted = np.bincount(k, weights=m, minlength=9)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, v, col, t, yl in [(axes[0], count, GREY, "Histogram: each pixel adds 1", "number of pixels"),
                              (axes[1], weighted, ACCENT, "Weighted histogram: each pixel adds |∇I|",
                               "sum of |∇I|")]:
        ax.bar(CENTRES, v, width=16, color=col)
        ax.set_xticks(np.arange(0, 181, 20))
        ax.set_xlabel("θ (°), 9 bins of 20°"); ax.set_ylabel(yl)
        ax.set_title(t, fontsize=13)
    save(fig, "histogram_basics.png")


def histogram_link(G, GXc, GYc, A, M):
    """Slide 2.2: the same 64 pixels, histogram of grey level I -> of theta -> of theta weighted by |grad I|."""
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    ax.imshow(G, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    yy, xx = np.mgrid[0:8, 0:8]
    s = 0.9 / np.abs(np.hypot(GXc, GYc)).max()
    ax.quiver(xx - GXc * s / 2, yy - GYc * s / 2, GXc * s, GYc * s, angles="xy", scale_units="xy", scale=1,
              color="#E8710A", width=0.009, headwidth=3.5, headlength=3.5, headaxislength=3, minlength=0)
    for k in range(9):
        ax.axhline(k - 0.5, color="white", lw=0.4); ax.axvline(k - 0.5, color="white", lw=0.4)
    off(ax)
    save(fig, "hist_cell.png", bbox_inches="tight", pad_inches=0.02, dpi=200)

    def bars(vals, centres, width, ticks, xlabel, ylabel, col, name, xlim):
        fig, ax = plt.subplots(figsize=(3.6, 2.5))
        ax.bar(centres, vals, width=width, color=col)
        ax.set_xticks(ticks); ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=11); ax.set_ylabel(ylabel, fontsize=11)
        ax.tick_params(labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        save(fig, name, bbox_inches="tight", pad_inches=0.04, dpi=200)

    g = G.ravel()
    bars(np.bincount(g // 32, minlength=8), np.arange(8) * 32 + 16, 27, np.arange(0, 257, 64),
         "grey level I (8 bins of 32)", "pixels", GREY, "hist_intensity.png", (0, 256))
    k = (A.ravel() // 20).astype(int)
    bars(np.bincount(k, minlength=9), CENTRES, 16, np.arange(0, 181, 60), "θ (°), 9 bins of 20°",
         "pixels", GREY, "hist_theta.png", (0, 180))
    bars(np.bincount(k, weights=M.ravel(), minlength=9), CENTRES, 16, np.arange(0, 181, 60),
         "θ (°), 9 bins of 20°", "sum of |∇I|", BLUE, "hist_weighted.png", (0, 180))


# ------------------------------------------------------------------ part 3
def thumbs(window, gray, mag):
    def one(img, name, cmap=None, draw=None, **kw):
        fig, ax = plt.subplots(figsize=(1.4, 2.8))
        ax.imshow(img, cmap=cmap, **kw); off(ax)
        if draw:
            draw(ax)
        save(fig, name, pad_inches=0.02)

    def grid(ax, lw=0.5):
        for k in range(0, 65, 8):
            ax.axvline(k - 0.5, color="white", lw=lw)
        for k in range(0, 129, 8):
            ax.axhline(k - 0.5, color="white", lw=lw)

    one(window, "thumb_input.png")
    one(np.sqrt(window / 255.0), "thumb_gamma.png")
    one(mag, "thumb_grad.png", cmap="gray_r", vmax=np.percentile(mag, 99))
    one(window, "thumb_cells.png", draw=lambda ax: (grid(ax), ax.add_patch(
        Rectangle((CX * 8 - .5, CY * 8 - .5), 8, 8, fill=False, ec=HILITE, lw=2))))
    one(window, "thumb_block.png", draw=lambda ax: (grid(ax), ax.add_patch(
        Rectangle((CX * 8 - .5, CY * 8 - .5), 16, 16, fill=False, ec=BLUE, lw=2.2))))
    _, glyph = hog(window, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys", visualize=True, channel_axis=-1)
    one(glyph, "thumb_hog.png", cmap="gray", vmax=np.percentile(glyph, 99.5))


def locator(rgb, window):
    x, y, w, h = MF.PERSON_BOX
    m = 160
    y0, x0 = max(0, y - 60), max(0, x - m)
    reg = rgb[y0:y + h + 60, x0:x + w + m]
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.6), gridspec_kw={"width_ratios": [2.2, 0.75, 1.1]})
    axes[0].imshow(reg); off(axes[0])
    axes[0].add_patch(Rectangle((x - x0, y - y0), w, h, fill=False, ec=HILITE, lw=2.5))
    axes[0].set_title("Campus photo", fontsize=12)
    axes[1].imshow(window); off(axes[1])
    axes[1].add_patch(Rectangle((CX * 8 - .5, CY * 8 - .5), 8, 8, fill=False, ec=HILITE, lw=2))
    axes[1].set_title("64×128 window", fontsize=12)
    axes[2].imshow(window[CY * 8:CY * 8 + 8, CX * 8:CX * 8 + 8], interpolation="nearest"); off(axes[2])
    axes[2].set_title(f"cell ({CY}, {CX}), 8×8 px", fontsize=12)
    save(fig, "locator.png")


def grad_sigma(gray):
    g = gray.astype(np.float64)
    mags = []
    for s in (0, 1, 2):
        gs = cv2.GaussianBlur(g, (0, 0), s) if s else g
        mags.append(gradients(gs)[2])
    vmax = np.percentile(mags[0], 99)
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 4.4))
    for ax, mg, s in zip(axes, mags, (0, 1, 2)):
        ax.imshow(mg, cmap="gray_r", vmax=vmax); off(ax)
        ax.set_title(f"σ = {s}" + ("\n(no smoothing)" if s == 0 else "\n"), fontsize=12)
    save(fig, "grad_sigma.png")


def grad_zoom(window, gray, gx, gy):
    sl = (slice(CY * 8, CY * 8 + 8), slice(CX * 8, CX * 8 + 8))
    I = gray[sl].astype(int)
    GX, GY = gx[sl].astype(int), gy[sl].astype(int)
    r, c = PIX
    lim = np.abs(np.r_[GX.ravel(), GY.ravel()]).max()
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), gridspec_kw={"width_ratios": [0.55, 1, 1, 1]})
    ax = axes[0]
    ax.imshow(window); off(ax)
    ax.add_patch(Rectangle((CX * 8 - .5, CY * 8 - .5), 8, 8, fill=False, ec=HILITE, lw=2.5))
    ax.set_title("window", fontsize=12)
    ax = axes[1]
    ax.imshow(I, cmap="gray", vmin=0, vmax=255, extent=(-.5, 7.5, 7.5, -.5))
    ax.set_xlim(-.5, 7.5); ax.set_ylim(7.5, -.5)
    for rr in range(8):
        for cc in range(8):
            ax.text(cc, rr, str(I[rr, cc]), ha="center", va="center", fontsize=11,
                    color="black" if I[rr, cc] > 110 else "white")
    for (dr, dc), col in [((0, -1), BLUE), ((0, 1), BLUE), ((-1, 0), RED), ((1, 0), RED)]:
        ax.add_patch(Rectangle((c + dc - .45, r + dr - .45), .9, .9, fill=False, ec=col, lw=2.4))
    ax.add_patch(Rectangle((c - .45, r - .45), .9, .9, fill=False, ec=HILITE, lw=2.4, ls="--"))
    ax.set_title("Intensity I of the orange cell", fontsize=13, fontweight="bold"); off(ax)
    number_grid(axes[2], GX, "Gx = I(x+1) − I(x−1)", cmap="RdBu_r", vlim=lim, fs=11, circle=[((r, c), BLUE)])
    number_grid(axes[3], GY, "Gy = I(y+1) − I(y−1)", cmap="RdBu_r", vlim=lim, fs=11, circle=[((r, c), RED)])
    save(fig, "grad_zoom.png")
    return I, GX, GY


def grad_arrows_cell(gray, gx, gy, mag, ang):
    """Gradient arrows on the cell (and its 1-pixel ring) drawn over the intensities."""
    y0, x0 = CY * 8, CX * 8
    I = gray[y0:y0 + 8, x0:x0 + 8]
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.imshow(I, cmap="gray", vmin=0, vmax=255, extent=(-.5, 7.5, 7.5, -.5))
    s = 1.0 / mag[y0:y0 + 8, x0:x0 + 8].max() * 0.95
    for r in range(8):
        for c in range(8):
            u, v = gx[y0 + r, x0 + c] * s, gy[y0 + r, x0 + c] * s
            ax.add_patch(FancyArrowPatch((c - u / 2, r - v / 2), (c + u / 2, r + v / 2), arrowstyle="-|>",
                                         mutation_scale=9, color=HILITE, lw=1.6))
    ax.add_patch(Circle(PIX[::-1], 0.48, fill=False, ec=BLUE, lw=2.2))
    ax.set_xlim(-.5, 7.5); ax.set_ylim(7.5, -.5); off(ax)
    ax.set_title("∇I = (Gx, Gy): arrow length ∝ |∇I|", fontsize=13)
    save(fig, "grad_arrows_cell.png")


def grad_magphase(GX, GY, A, M):
    r, c = PIX
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    lim = np.abs(np.r_[GX.ravel(), GY.ravel()]).max()
    number_grid(axes[0], GX, "Gx", cmap="RdBu_r", vlim=lim, fs=11, circle=[((r, c), BLUE)])
    number_grid(axes[1], GY, "Gy", cmap="RdBu_r", vlim=lim, fs=11, circle=[((r, c), BLUE)])
    number_grid(axes[2], M, "|∇I| = √(Gx² + Gy²)", cmap="Greys", vlim=None, fs=11, circle=[((r, c), BLUE)],
                bg=M / M.max() * 0.8)
    number_grid(axes[3], A, "θ = atan2(Gy, Gx) mod 180°", cmap="twilight", vlim=None, fs=11,
                circle=[((r, c), BLUE)], bg=A)
    save(fig, "grad_magphase.png")


def block_grid(window):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 6.2))
    for ax in axes:
        ax.imshow(window, alpha=0.55)
        for k in range(0, 65, 8):
            ax.axvline(k - .5, color="white", lw=.8)
        for k in range(0, 129, 8):
            ax.axhline(k - .5, color="white", lw=.8)
        off(ax)
    ax = axes[0]
    ax.add_patch(Rectangle((CX * 8 - .5, CY * 8 - .5), 16, 16, fill=False, ec=BLUE, lw=3))
    ax.add_patch(Rectangle(((CX + 1) * 8 - .5 + .6, CY * 8 - .5 + .6), 16 - 1.2, 16 - 1.2, fill=False, ec=HILITE,
                           lw=3, ls="--"))
    ax.set_title("Two neighbouring blocks\nstride 8 px = 1 cell", fontsize=12)
    ax = axes[1]
    cy, cx = CY + 1, CX + 1
    ax.add_patch(Rectangle((cx * 8 - .5, cy * 8 - .5), 8, 8, fc=HILITE, alpha=.7, ec="none"))
    for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (0, -1), (0, 0)]):
        inset = 0.6 * k
        ax.add_patch(Rectangle(((cx + dx) * 8 - .5 + inset, (cy + dy) * 8 - .5 + inset), 16 - 2 * inset,
                               16 - 2 * inset, fill=False, ec=[BLUE, RED, "#2E7D32", "#6A1B9A"][k], lw=2.2))
    ax.set_title("One cell (orange) is in\n4 blocks", fontsize=12)
    save(fig, "block_grid.png")


def block_contrast(gray):
    vs = []
    for k in (0.4, 1.0):
        _, _, mg, an = gradients(gray.astype(np.float64) * k)
        vs.append(cell_histograms(mg, an)[CY:CY + 2, CX:CX + 2].reshape(-1))
    dark, normal = vs
    l2 = [v / np.sqrt(np.sum(v ** 2) + 1e-10) for v in vs]
    x = np.arange(36)
    fig = plt.figure(figsize=(12, 6.2))
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1, 6], hspace=0.6, wspace=0.08)
    axi = fig.add_subplot(gs[:, 0]); off(axi)
    both = np.hstack([np.clip(gray * 0.4, 0, 255), np.full((128, 4), 255), gray]).astype(np.uint8)
    axi.imshow(both, cmap="gray", vmin=0, vmax=255)
    axi.add_patch(Rectangle((CX * 8 - .5, CY * 8 - .5), 16, 16, fill=False, ec=BLUE, lw=2))
    axi.add_patch(Rectangle((68 + CX * 8 - .5, CY * 8 - .5), 16, 16, fill=False, ec=BLUE, lw=2))
    axi.set_title("dark (× 0.4)   normal", fontsize=11)
    ax = fig.add_subplot(gs[0, 1])
    ax.bar(x - 0.2, dark, 0.4, color="#4A4A4A", label="dark (× 0.4)")
    ax.bar(x + 0.2, normal, 0.4, color="#B0B0B0", label="normal")
    ax.set_title("1. Raw block vector v (36 values): scales with the contrast", fontsize=12)
    ax.legend(fontsize=10, frameon=False, ncol=2)
    ax = fig.add_subplot(gs[1, 1])
    ax.bar(x, l2[1], 0.8, color=ACCENT, label="normal")
    ax.plot(x, l2[0], "o", color=HILITE, ms=4, label="dark")
    ax.axhline(0.2, color=RED, ls="--", lw=1.2)
    ax.text(35.6, 0.205, "0.2", color=RED, fontsize=10, ha="right", va="bottom")
    ax.set_title("2. After L2-norm  v / √(‖v‖² + ε²): dark and normal give the same vector", fontsize=12)
    ax.legend(fontsize=10, frameon=False, ncol=2, loc="upper left")
    ax = fig.add_subplot(gs[2, 1])
    hys = l2hys(normal)
    ax.bar(x, np.minimum(l2[1], 0.2), 0.8, color="#C9D3E6", label="clipped at 0.2")
    ax.bar(x, hys, 0.4, color=ACCENT, label="renormalized")
    ax.set_title("3. L2-Hys: clip at 0.2, then L2-normalize again (no single edge dominates)", fontsize=12)
    ax.set_ylim(0, 0.38)
    ax.legend(fontsize=10, frameon=False, ncol=2, loc="upper right")
    for a in fig.axes[1:]:
        for k in (9, 18, 27):
            a.axvline(k - .5, color="0.8", lw=1)
        a.set_xticks([4, 13, 22, 31]); a.set_xticklabels(["cell 1", "cell 2", "cell 3", "cell 4"])
    save(fig, "block_contrast.png")
    print("max |L2(dark) - L2(normal)| =", np.abs(l2[0] - l2[1]).max())


def hog_vector(window):
    feat = hog(window, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys",
               feature_vector=False, channel_axis=-1)       # (15, 7, 2, 2, 9)
    vec = feat.ravel()
    cols = [BLUE, HILITE, "#2E7D32"]
    fig = plt.figure(figsize=(13, 6))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 4.2], height_ratios=[1.2, 1], hspace=0.45, wspace=0.12)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(window, alpha=.6); off(ax)
    for k in range(0, 65, 8):
        ax.axvline(k - .5, color="white", lw=.6)
    for k in range(0, 129, 8):
        ax.axhline(k - .5, color="white", lw=.6)
    for b, col in enumerate(cols):
        ins = 0.7 * b
        ax.add_patch(Rectangle((b * 8 - .5 + ins, -.5 + ins), 16 - 2 * ins, 16 - 2 * ins, fill=False, ec=col, lw=2.4))
    ax.set_title("7 × 15 = 105 blocks,\nscanned row by row", fontsize=12)
    ax = fig.add_subplot(gs[0, 1])
    b1 = feat[0, 0].reshape(-1)
    shades = ["#1F4E9A", "#4F7CC4", "#8FAADC", "#BCCDEB"]
    for k in range(4):
        ax.bar(np.arange(k * 9, k * 9 + 9), b1[k * 9:k * 9 + 9], 0.8, color=shades[k])
        ax.text(k * 9 + 4, b1.max() * 1.05, f"cell {k + 1}: 9 bins", ha="center", fontsize=10)
    ax.set_xlim(-1, 36); ax.set_ylim(0, b1.max() * 1.2)
    ax.set_xticks([0, 9, 18, 27, 35])
    ax.set_title("Block 1 after L2-Hys = 2 × 2 cells × 9 bins = 36 values", fontsize=12, color=BLUE)
    ax = fig.add_subplot(gs[1, 1])
    ax.vlines(np.arange(vec.size), 0, vec, color="#B8B8B8", lw=0.6)
    for b, col in enumerate(cols):
        seg = np.arange(b * 36, b * 36 + 36)
        ax.vlines(seg, 0, vec[seg], color=col, lw=0.9)
    ax.set_xlim(-10, vec.size + 10)
    ax.set_xticks([0, 1000, 2000, 3000, vec.size])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title(f"HOG vector x: 105 blocks × 36 = {vec.size} values (block 1, 2, 3 coloured)", fontsize=12)
    save(fig, "hog_vector.png")


def glyph_build(wmag, wang):
    h = cell_histograms(wmag, wang)[CY, CX]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ax.bar(CENTRES, h, width=16, color=ACCENT)
    ax.set_xticks(CENTRES); ax.set_xticklabels([f"{c:.0f}" for c in CENTRES], fontsize=9)
    ax.set_xlabel("bin centre θⱼ (°)"); ax.set_title("Histogram of the orange cell", fontsize=12)
    ax = axes[1]
    ax.set_facecolor("black")
    hn = h / h.max()
    for c, v in zip(CENTRES, hn):
        t = np.deg2rad(c + 90)              # glyph line along the edge = normal to the gradient
        dx, dy = 0.45 * np.cos(t), 0.45 * np.sin(t)
        ax.plot([-dx, dx], [dy, -dy], color=str(v), lw=1 + 4 * v)
    ax.set_xlim(-.5, .5); ax.set_ylim(-.5, .5); ax.set_aspect("equal"); off(ax)
    ax.set_title("Glyph: one line per bin, along\nthe edge (θⱼ + 90°), brightness ∝ hⱼ", fontsize=11)
    save(fig, "glyph_build.png")


# ------------------------------------------------------------------ part 4
def opencv_hog():
    d = cv2.HOGDescriptor()
    d.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return d


def score(d, w, img64x128_bgr):
    x = d.compute(img64x128_bgr).ravel()
    return float(x @ w[:-1] + w[-1])


def montage(imgs, rows, cols, name, border=2):
    h, w = imgs[0].shape[:2]
    M = np.full((rows * (h + border) + border, cols * (w + border) + border, 3), 255, np.uint8)
    for i, im in enumerate(imgs[:rows * cols]):
        r, c = divmod(i, cols)
        M[border + r * (h + border):border + r * (h + border) + h,
          border + c * (w + border):border + c * (w + border) + w] = im
    cv2.imwrite(str(OUT / name), M)
    print("wrote", OUT / name)


def training_examples():
    pos_files = sorted(glob.glob(str(INRIA / "pedestrians" / "*.png")))
    neg_files = sorted(glob.glob(str(INRIA / "no_pedestrians" / "*.png")))
    pick = RNG.choice(len(pos_files), 6, replace=False)
    pos = [cv2.imread(pos_files[i])[16:144, 16:80] for i in pick]
    montage(pos, 2, 3, "train_pos.png")
    neg = []
    for i in RNG.choice(len(neg_files), 6, replace=False):
        im = cv2.imread(neg_files[i]); H, W = im.shape[:2]
        y, x = RNG.integers(0, H - 128), RNG.integers(0, W - 64)
        neg.append(im[y:y + 128, x:x + 64])
    montage(neg, 2, 3, "train_neg.png")
    # hard negatives: highest-scoring false detections of the OpenCV (INRIA-trained) detector on person-free photos
    d = opencv_hog()
    hard = []
    for f in neg_files[::4]:
        im = cv2.imread(f)
        big = cv2.resize(im, None, fx=1.6, fy=1.6)
        rects, wts = d.detectMultiScale(big, winStride=(8, 8), padding=(0, 0), scale=1.1)
        for (x, y, w_, h_), s in zip(rects, np.ravel(wts)):
            crop = big[max(0, y):y + h_, max(0, x):x + w_]
            if crop.size:
                hard.append((float(s), cv2.resize(crop, (64, 128))))
    hard.sort(key=lambda t: -t[0])
    print("hard negatives found:", len(hard))
    montage([h for _, h in hard[:6]], 2, 3, "train_hard.png")


def detection_steps(bgr):
    d = opencv_hog()
    big = cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
    rects, wts = d.detectMultiScale(big, winStride=(8, 8), padding=(16, 16), scale=1.05, groupThreshold=0)
    wts = np.ravel(wts)
    keep = np.array(cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], wts.tolist(), 0.3, 0.4)).ravel()
    print("raw windows above threshold:", len(rects), " after NMS:", len(keep))
    # pyramid panel: 3 levels, the 64x128 window drawn at its fixed pixel size
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax = axes[0]
    H, W = big.shape[:2]
    xoff = 0
    for k, s in enumerate((1.0, 0.6, 0.36)):
        lvl = cv2.resize(rgb, (int(W * s), int(H * s)))
        ax.imshow(lvl, extent=(xoff, xoff + lvl.shape[1], lvl.shape[0], 0))
        ax.add_patch(Rectangle((xoff + 0.55 * lvl.shape[1], 0.3 * lvl.shape[0]), 64, 128,
                               fill=False, ec=HILITE, lw=2))
        xoff += lvl.shape[1] + 60
    ax.set_xlim(0, xoff); ax.set_ylim(H, 0); off(ax)
    ax.set_title("1. Image pyramid: the window stays 64×128,\nthe image shrinks (scale step 1.05)", fontsize=12)
    x0, y0, x1, y1 = 0, 0, big.shape[1], big.shape[0]
    for ax, idx, t, lw in [(axes[1], range(len(rects)), f"2. Sliding window + SVM score:\n{len(rects)} windows with f(x) > 0", 1),
                           (axes[2], keep, f"3. Non-maximum suppression:\n{len(keep)} detections", 3)]:
        ax.imshow(rgb[y0:y1, x0:x1]); off(ax)
        for i in idx:
            rx, ry, rw, rh = rects[i]
            ax.add_patch(Rectangle((rx - x0, ry - y0), rw, rh, fill=False, ec=HILITE, lw=lw))
        ax.set_title(t, fontsize=12)
    save(fig, "detection_steps.png")
    return rects, wts, keep, big


def detect(d, bgr, scale=2.0):
    big = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    rects, wts = d.detectMultiScale(big, winStride=(8, 8), padding=(16, 16), scale=1.05, groupThreshold=0)
    wts = np.ravel(wts)
    keep = np.array(cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], wts.tolist(), 0.3, 0.4)).ravel() \
        if len(rects) else []
    return [(np.array(rects[i]) / scale).astype(int) for i in keep]


def results_campus(bgr1, bgr2):
    d = opencv_hog()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    for ax, b, name in [(axes[0], bgr1, "001119"), (axes[1], bgr2, "001358")]:
        boxes = detect(d, b)
        ax.imshow(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)); off(ax)
        for (x, y, w, h) in boxes:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=HILITE, lw=2.5))
        ax.set_title(f"Campus photo {name}: {len(boxes)} detections", fontsize=12)
        print(name, "detections", len(boxes))
    save(fig, "results_campus.png")


# ------------------------------------------------------------------ part 5
def robustness():
    """Detector score f(x) = w·x + b of OpenCV's INRIA-trained HOG detector on one INRIA crop, under changes."""
    d = opencv_hog()
    w = np.ravel(cv2.HOGDescriptor_getDefaultPeopleDetector())
    files = sorted(glob.glob(str(INRIA / "pedestrians" / "*.png")))
    best = max(files[:300], key=lambda f: score(d, w, cv2.imread(f)[16:144, 16:80]))
    full = cv2.imread(best)
    base = full[16:144, 16:80]
    rot = lambda a: cv2.warpAffine(full, cv2.getRotationMatrix2D((48, 80), a, 1.0), (96, 160),
                                   borderMode=cv2.BORDER_REFLECT)[16:144, 16:80]
    occl = base.copy(); occl[64:] = 128
    variants = [("original", base),
                ("darker\n(× 0.35)", (base * 0.35).astype(np.uint8)),
                ("low contrast\n(× 0.4 + 90)", (base * 0.4 + 90).astype(np.uint8)),
                ("mirrored", base[:, ::-1].copy()),
                ("rotated 30°", rot(30)),
                ("rotated 90°", rot(90)),
                ("lower half\noccluded", occl)]
    s = [score(d, w, v) for _, v in variants]
    fig = plt.figure(figsize=(12, 4.6))
    gs = GridSpec(2, len(variants), figure=fig, height_ratios=[1.25, 1], hspace=0.35)
    for k, (t, v) in enumerate(variants):
        ax = fig.add_subplot(gs[0, k]); off(ax)
        ax.imshow(cv2.cvtColor(v, cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=11)
    ax = fig.add_subplot(gs[1, :])
    ax.bar(np.arange(len(s)), s, 0.55, color=[ACCENT if v > 0 else RED for v in s])
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(np.arange(len(s))); ax.set_xticklabels([t.replace("\n", " ") for t, _ in variants], fontsize=10)
    ax.set_ylabel("SVM score f(x)")
    ax.text(-0.4, -0.12 * max(s), "f(x) > 0: person, f(x) < 0: not a person", ha="left", va="top", fontsize=10)
    save(fig, "robustness.png")
    print("scores:", dict(zip([t.replace("\n", " ") for t, _ in variants], np.round(s, 2))))


def face_hog():
    img = skdata.astronaut()
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    crop = g[20:220, 130:330]
    _, glyph = hog(crop, orientations=9, pixels_per_cell=(10, 10), cells_per_block=(2, 2), visualize=True)
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
    axes[0].imshow(crop, cmap="gray"); off(axes[0])
    axes[1].imshow(glyph, cmap="gray", vmax=np.percentile(glyph, 99.5)); off(axes[1])
    axes[0].set_title("face", fontsize=12); axes[1].set_title("its HOG", fontsize=12)
    save(fig, "face_hog.png")


# ------------------------------------------------------------------ appendix
def app_gamma(window):
    w = window / 255.0
    fig, axes = plt.subplots(2, 4, figsize=(9, 8.4))
    for ax, im, t in [(axes[0, 0], w, "RGB (no correction)"), (axes[0, 1], np.sqrt(w), "√ gamma compression"),
                      (axes[0, 2], np.log1p(255 * w) / np.log(256), "log compression"),
                      (axes[0, 3], cv2.cvtColor(window, cv2.COLOR_RGB2GRAY), "grayscale")]:
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None); off(ax); ax.set_title(t, fontsize=11)
    mags = [gradients(window[..., k])[2] for k in range(3)]
    vmax = np.percentile(np.max(mags, axis=0), 99)
    for ax, m, t in zip(axes[1], mags + [np.max(mags, axis=0)],
                        ["|∇R|", "|∇G|", "|∇B|", "max over channels"]):
        ax.imshow(m, cmap="gray_r", vmax=vmax); off(ax); ax.set_title(t, fontsize=11)
    save(fig, "app_gamma.png")


def app_dirderiv(gx, gy):
    r, c = CY * 8 + PIX[0], CX * 8 + PIX[1]
    gvec = np.array([gx[r, c], -gy[r, c]])               # y up for the drawing
    G = np.hypot(*gvec)
    phi = np.arctan2(gvec[1], gvec[0])
    alpha = np.deg2rad(50)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); off(ax)
    e = np.array([-np.sin(phi), np.cos(phi)])
    ax.plot([-1.1 * e[0], 1.1 * e[0]], [-1.1 * e[1], 1.1 * e[1]], color=GREY, ls="--", lw=1.5)
    ax.text(*(1.0 * e + 0.05), "edge", color=GREY, fontsize=11)
    ax.annotate("", xy=(np.cos(phi), np.sin(phi)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=HILITE, lw=2.5))
    ax.text(1.02 * np.cos(phi), 1.02 * np.sin(phi), " ∇I", color=HILITE, fontsize=13)
    u = np.array([np.cos(phi + alpha), np.sin(phi + alpha)]) * 0.8
    ax.annotate("", xy=u, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5))
    ax.text(u[0] * 1.08, u[1] * 1.08, "u", color=BLUE, fontsize=13)
    ax.set_title(f"blue pixel: |∇I| = {G:.0f}", fontsize=12)
    ax = axes[1]
    a = np.linspace(0, 360, 361)
    ax.plot(a, G * np.cos(np.deg2rad(a)), color=BLUE, lw=2)
    ax.axhline(0, color="0.6", lw=1)
    for x_, t in [(0, "max: along ∇I"), (90, "0: along the edge"), (180, "min")]:
        ax.plot(x_, G * np.cos(np.deg2rad(x_)), "o", color=HILITE)
        ax.annotate(t, (x_, G * np.cos(np.deg2rad(x_))), textcoords="offset points", xytext=(6, 6), fontsize=10)
    ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xlabel("α (°), angle between u and ∇I")
    ax.set_ylabel("Dᵤ I"); ax.set_title("Dᵤ I = |∇I| cos α", fontsize=12)
    save(fig, "app_dirderiv.png")


def app_norms(wmag, wang):
    v = cell_histograms(wmag, wang)[CY:CY + 2, CX:CX + 2].reshape(-1)
    eps = 1e-5
    schemes = [("L1-norm  v / (‖v‖₁ + ε)", v / (v.sum() + eps)),
               ("L1-sqrt  √(v / (‖v‖₁ + ε))", np.sqrt(v / (v.sum() + eps))),
               ("L2-norm  v / √(‖v‖₂² + ε²)", v / np.sqrt((v ** 2).sum() + eps ** 2)),
               ("L2-Hys  L2-norm → clip at 0.2 → L2-norm", l2hys(v))]
    fig, axes = plt.subplots(4, 1, figsize=(8, 7), sharex=True)
    for ax, (t, y) in zip(axes, schemes):
        ax.bar(np.arange(36), y, color=ACCENT); ax.set_title(t, fontsize=12)
        for k in (9, 18, 27):
            ax.axvline(k - .5, color="0.8", lw=1)
    axes[-1].set_xticks([4, 13, 22, 31]); axes[-1].set_xticklabels(["cell 1", "cell 2", "cell 3", "cell 4"])
    fig.tight_layout()
    save(fig, "app_norms.png")


def app_svm():
    """Schematic: maximum-margin hyperplane, margins and support vectors."""
    wv, b = np.array([1.0, 1.0]) / np.sqrt(2), -3.5
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    xs = np.linspace(0, 7, 2)
    for off_, ls in [(0, "-"), (1, "--"), (-1, "--")]:
        ax.plot(xs, (off_ - b - wv[0] * xs) / wv[1], color=ACCENT, lw=2 if off_ == 0 else 1.3, ls=ls)
    pos, neg = [], []
    while len(pos) < 16 or len(neg) < 16:
        p = RNG.uniform(0, 7, 2); f = wv @ p + b
        if f > 1.15 and len(pos) < 16: pos.append(p)
        if f < -1.15 and len(neg) < 16: neg.append(p)
    sv_pos = [np.array([3.2, 1.0]) + 0 * wv, np.array([1.6, 4.0])]
    sv_pos = [p + (1 - (wv @ p + b)) * wv for p in sv_pos]
    sv_neg = [np.array([3.0, 2.0])]
    sv_neg = [p + (-1 - (wv @ p + b)) * wv for p in sv_neg]
    pos, neg = np.array(pos + sv_pos), np.array(neg + sv_neg)
    ax.scatter(*pos.T, s=40, c=HILITE, zorder=3, label="person (y = +1)")
    ax.scatter(*neg.T, s=46, marker="x", c=GREY, zorder=3, label="non-person (y = −1)")
    for p in sv_pos + sv_neg:
        ax.add_patch(Circle(p, 0.22, fill=False, ec="black", lw=1.4, zorder=4))
    ax.text(5.6, 0.25, "wᵀx + b = 0", color=ACCENT, fontsize=11)
    ax.text(0.2, 6.55, "support vectors circled; margin = 2 / ‖w‖", fontsize=10)
    ax.set_xlim(0, 7); ax.set_ylim(0, 7); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.set_title("Linear SVM (schematic)", fontsize=12)
    save(fig, "app_svm.png")


def app_nms(rects, wts, keep, big):
    """Close-up of one person: overlapping raw windows, IoU, and the box kept by NMS."""
    i0 = keep[np.argmax(wts[keep])]
    rx, ry, rw, rh = rects[i0]
    pad = 70
    x0, y0 = max(0, rx - pad), max(0, ry - pad)
    crop = cv2.cvtColor(big[y0:ry + rh + pad, x0:rx + rw + pad], cv2.COLOR_BGR2RGB)

    def iou(a, b):
        ax1, ay1, aw, ah = a; bx1, by1, bw, bh = b
        ix = max(0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1)); iy = max(0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
        inter = ix * iy
        return inter / (aw * ah + bw * bh - inter)
    near = [i for i in range(len(rects)) if iou(rects[i], rects[i0]) > 0.4]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.6))
    for ax, idx, t in [(axes[0], near, f"{len(near)} overlapping windows\n(IoU > 0.4 with the best one)"),
                       (axes[1], [i0], f"kept: highest score\nf(x) = {wts[i0]:.2f}")]:
        ax.imshow(crop); off(ax)
        for i in idx:
            x, y, w, h = rects[i]
            ax.add_patch(Rectangle((x - x0, y - y0), w, h, fill=False, ec=HILITE, lw=1 if len(idx) > 1 else 3))
        ax.set_title(t, fontsize=11)
    save(fig, "app_nms.png")


def main():
    bgr, rgb, window, gray = load()
    bgr2 = cv2.imread(str(ROOT / "Dataset" / "001358.jpg"))
    gx, gy, mag, ang = gradients(gray)
    sl = (slice(CY * 8, CY * 8 + 8), slice(CX * 8, CX * 8 + 8))
    A = np.rint(ang[sl]).astype(int) % 180
    M = np.rint(mag[sl]).astype(int)
    r, c = PIX
    print(f"blue pixel {PIX}: Gx = {gx[sl][r, c]:.0f}, Gy = {gy[sl][r, c]:.0f}, |g| = {M[r, c]}, theta = {A[r, c]}")

    feature_examples(rgb, window, gray)
    feature_space()
    viola_jones(bgr2)
    vj_cascade()
    vj_adaboost()
    histogram_basics(A, M)
    histogram_link(gray[sl], gx[sl], gy[sl], A, M)
    thumbs(window, gray, mag)
    locator(rgb, window)
    grad_sigma(gray)
    _, GX, GY = grad_zoom(window, gray, gx, gy)
    grad_arrows_cell(gray, gx, gy, mag, ang)
    grad_magphase(GX, GY, A, M)
    block_grid(window)
    block_contrast(gray)
    hog_vector(window)
    glyph_build(mag, ang)
    training_examples()
    rects, wts, keep, big = detection_steps(bgr)
    results_campus(bgr, bgr2)
    robustness()
    face_hog()
    app_gamma(window)
    app_dirderiv(gx, gy)
    app_norms(mag, ang)
    app_svm()
    app_nms(rects, wts, keep, big)


if __name__ == "__main__":
    main()
