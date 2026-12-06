"""Generate the HOG figures used in the slides.

Run with the cv_hog conda env:
    python scripts/make_figures.py [path/to/photo.jpg]

Every figure is computed from a real photo (default: Dataset/001119.jpg,
an HCMUT campus photo). Output: figures/*.png
"""
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from skimage.feature import hog

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

PHOTO = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Dataset" / "001119.jpg"
# Person used for the step-by-step figures (x, y, w, h in the photo), 1:2 aspect ratio.
# About 16 px of margin in the 64x128 window, as in the paper (Sec. 6.5).
PERSON_BOX = (504, 226, 90, 180)

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],  # fallbacks for ∇ and ⟂
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})
ACCENT = "#1F4E9A"   # HCMUT-like blue
HILITE = "#E36C0A"   # orange highlight


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def gradients(gray):
    """Centred [-1, 0, 1] derivative, no smoothing (Dalal & Triggs default)."""
    g = gray.astype(np.float64)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0  # unsigned orientation
    return gx, gy, mag, ang


def show(ax, img, title, cmap="gray", **kw):
    ax.imshow(img, cmap=cmap, **kw)
    ax.set_title(title, fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def cell_histograms(mag, ang, cell=8, bins=9):
    """Magnitude-weighted votes, linear interpolation between bin centres."""
    h, w = mag.shape
    ny, nx = h // cell, w // cell
    width = 180.0 / bins
    hist = np.zeros((ny, nx, bins))
    pos = ang / width - 0.5          # bin centres at (k + 0.5) * width
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    for cy in range(ny):
        for cx in range(nx):
            sl = (slice(cy * cell, (cy + 1) * cell), slice(cx * cell, (cx + 1) * cell))
            m, l, f = mag[sl].ravel(), lo[sl].ravel(), frac[sl].ravel()
            np.add.at(hist[cy, cx], l % bins, m * (1 - f))
            np.add.at(hist[cy, cx], (l + 1) % bins, m * f)
    return hist


def l2hys(v, clip=0.2, eps=1e-5):
    v = v / np.sqrt(np.sum(v ** 2) + eps ** 2)
    v = np.minimum(v, clip)
    return v / np.sqrt(np.sum(v ** 2) + eps ** 2)


def vote_pixels(window, wmag, wang, hist, cy, cx, centres):
    """Figure: the 8x8 orientation and magnitude values of one cell, two pixels traced into the bins."""
    from matplotlib.patches import Circle, ConnectionPatch
    from matplotlib.gridspec import GridSpec

    BLUE, RED = "#2F5FB3", "#C62828"
    sl = (slice(cy * 8, cy * 8 + 8), slice(cx * 8, cx * 8 + 8))
    A = np.rint(wang[sl]).astype(int) % 180      # shown values (rounded, unsigned)
    M = np.rint(wmag[sl]).astype(int)
    # Two pixels of this cell: an ordinary split and a wrap-around split (row, col inside the cell)
    picks = [((6, 2), BLUE), ((3, 0), RED)]

    def split(theta, m):
        pos = theta / 20 - 0.5
        lo = int(np.floor(pos)); f = pos - lo
        return [(lo % 9, m * (1 - f)), ((lo + 1) % 9, m * f)]

    fig = plt.figure(figsize=(15, 5.6))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1.05, 4, 4, 3.6], height_ratios=[4.2, 1.6],
                  wspace=0.12, hspace=0.18)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(window)
    ax0.add_patch(Rectangle((cx * 8 - 0.5, cy * 8 - 0.5), 8, 8, fill=False, ec=HILITE, lw=2.5))
    ax0.set_title("orange cell\n(8×8 px)", fontsize=12)
    ax0.axis("off")

    grids = []
    for k, (vals, title) in enumerate([(A, "Gradient direction θ (°, 0–180)"), (M, "Gradient magnitude |∇I|")]):
        ax = fig.add_subplot(gs[0, k + 1])
        ax.set_xlim(-0.5, 7.5); ax.set_ylim(7.5, -0.5); ax.set_aspect("equal")
        for i in range(9):
            ax.plot([i - 0.5, i - 0.5], [-0.5, 7.5], color="#D5DAE2", lw=0.8)
            ax.plot([-0.5, 7.5], [i - 0.5, i - 0.5], color="#D5DAE2", lw=0.8)
        for r in range(8):
            for c in range(8):
                ax.text(c, r, str(vals[r, c]), ha="center", va="center", fontsize=13, color="#1F1F1F",
                        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
        for (r, c), col in picks:
            ax.add_patch(Circle((c, r), 0.46, fill=False, ec=col, lw=2.5, zorder=5))
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.axis("off")
        ax.patch.set_alpha(0)
        grids.append(ax)

    # bins row
    axb = fig.add_subplot(gs[1, 1:3])
    axb.set_xlim(-0.05, 9.05); axb.set_ylim(-0.5, 1.05); axb.axis("off"); axb.patch.set_alpha(0)
    for j in range(9):
        axb.add_patch(Rectangle((j, 0), 1, 1, fill=False, ec="#8A8F98", lw=1.2))
        axb.text(j + 0.5, -0.32, f"{centres[j]:.0f}°", ha="center", va="center", fontsize=13, fontweight="bold")
    contrib = np.zeros((2, 9))
    for p, ((r, c), col) in enumerate(picks):
        theta, m = int(A[r, c]), int(M[r, c])
        parts = split(theta, m)
        for j, v in parts:
            contrib[p, j] = v
            axb.text(j + 0.5, 0.5, f"{v:g}", ha="center", va="center", fontsize=16, color=col, fontweight="bold")
            con = ConnectionPatch(xyA=(c, r + 0.46), coordsA=grids[1].transData, xyB=(j + 0.5, 1.0),
                                  coordsB=axb.transData, color=col, lw=1.8, ls="--",
                                  arrowstyle="-|>", mutation_scale=16, zorder=-1)
            fig.add_artist(con)

    # final histogram of the whole cell
    axh = fig.add_subplot(gs[:, 3])
    axh.bar(centres, hist[cy, cx], width=15, color="#C9D3E6")
    bottom = np.zeros(9)
    for p, ((_, _), col) in enumerate(picks):
        axh.bar(centres, contrib[p], width=15, bottom=bottom, color=col)
        bottom += contrib[p]
    axh.set_xticks(centres)
    axh.set_xticklabels([f"{c:.0f}" for c in centres], fontsize=11)
    axh.set_xlabel("bin centre (°)")
    axh.set_title("Sum of the votes of all 64 pixels\n(coloured: the two pixels traced)", fontsize=13)
    save(fig, "vote_pixels.png")


def main():
    bgr = cv2.imread(str(PHOTO))
    if bgr is None:
        sys.exit(f"cannot read {PHOTO}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    x, y, w, h = PERSON_BOX
    person_rgb = rgb[y:y + h, x:x + w]
    window = cv2.resize(person_rgb, (64, 128), interpolation=cv2.INTER_AREA)
    win_gray = cv2.cvtColor(window, cv2.COLOR_RGB2GRAY)
    cv2.imwrite(str(OUT / "window_64x128.png"), cv2.cvtColor(window, cv2.COLOR_RGB2BGR))

    # 0. Photo with the chosen person boxed
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.imshow(rgb)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=HILITE, lw=2.5))
    ax.axis("off")
    save(fig, "photo_with_box.png")

    # 1. Intensity profile + derivative along one row crossing the person
    row = y + int(0.55 * h)
    x0, x1 = x - 60, x + w + 60
    prof = gray_full[row, x0:x1].astype(float)
    d = np.zeros_like(prof)
    d[1:-1] = prof[2:] - prof[:-2]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1, 1.6, 1.6]})
    show(axes[0], rgb[row - 90:row + 90, x0:x1], "Image I(x, y)")
    axes[0].plot([0, x1 - x0 - 1], [90, 90], color=HILITE, lw=2)
    axes[0].set_xlim(-0.5, x1 - x0 - 0.5)
    axes[1].plot(np.arange(x0, x1), prof, color=ACCENT, lw=2)
    axes[1].set_title("Intensity along the orange row", fontsize=13)
    axes[1].set_xlabel("x (pixel)")
    axes[1].set_ylabel("I")
    axes[2].plot(np.arange(x0, x1), d, color=HILITE, lw=2)
    axes[2].axhline(0, color="0.6", lw=1)
    axes[2].set_title("Derivative  I(x+1) − I(x−1)", fontsize=13)
    axes[2].set_xlabel("x (pixel)")
    save(fig, "intensity_profile.png")

    # 2. Gradients on the person crop (upscaled crop of the photo for visibility)
    crop_gray = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2GRAY)
    gx, gy, mag, ang = gradients(crop_gray)
    lim = np.percentile(np.abs(np.r_[gx.ravel(), gy.ravel()]), 99)
    fig, axes = plt.subplots(1, 4, figsize=(12, 6))
    show(axes[0], person_rgb, "Input")
    show(axes[1], gx, "Gx  (mask [−1, 0, 1])", cmap="RdBu_r", vmin=-lim, vmax=lim)
    show(axes[2], gy, "Gy  (mask [−1, 0, 1]ᵀ)", cmap="RdBu_r", vmin=-lim, vmax=lim)
    show(axes[3], mag, "Magnitude |∇I|", cmap="gray_r", vmax=np.percentile(mag, 99))
    save(fig, "gradients.png")

    # 2b. Orientation map (hue = angle, brightness = magnitude)
    hsv = np.zeros(mag.shape + (3,), np.float32)
    hsv[..., 0] = ang * 2              # OpenCV hue range 0..360 for float images
    hsv[..., 1] = 1.0
    hsv[..., 2] = np.clip(mag / np.percentile(mag, 99), 0, 1)
    ori_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    fig, ax = plt.subplots(figsize=(3.2, 6))
    show(ax, ori_rgb, "Orientation θ (colour)\nweighted by |∇I|")
    save(fig, "orientation.png")

    # 3. Gradient arrows on a small patch (directional derivative / gradient slide)
    py, px = int(0.12 * h), int(0.30 * w)   # around the head/shoulder
    patch = crop_gray[py:py + 20, px:px + 20].astype(float)
    pgx, pgy, _, _ = gradients(patch)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(patch, cmap="gray")
    yy, xx = np.mgrid[1:19, 1:19]
    ax.quiver(xx, yy, pgx[1:19, 1:19], pgy[1:19, 1:19], color=HILITE,
              angles="xy", scale_units="xy", scale=np.abs(patch).max() / 3, width=0.006)
    ax.set_title("∇I at each pixel: points to the\nsteepest increase, normal to the edge", fontsize=13)
    ax.axis("off")
    save(fig, "gradient_arrows.png")

    # 4. 64x128 window: 8x8 cell grid + histogram of one highlighted cell
    wgx, wgy, wmag, wang = gradients(win_gray)
    hist = cell_histograms(wmag, wang)
    cy, cx = 3, 3   # cell near the shoulder
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), gridspec_kw={"width_ratios": [1, 1.6]})
    axes[0].imshow(window)
    for k in range(0, 65, 8):
        axes[0].axvline(k - 0.5, color="white", lw=0.7)
    for k in range(0, 129, 8):
        axes[0].axhline(k - 0.5, color="white", lw=0.7)
    axes[0].add_patch(Rectangle((cx * 8 - 0.5, cy * 8 - 0.5), 8, 8, fill=False, ec=HILITE, lw=3))
    axes[0].set_title("64×128 window = 8×16 cells", fontsize=13)
    axes[0].axis("off")
    centres = (np.arange(9) + 0.5) * 20
    axes[1].bar(centres, hist[cy, cx], width=16, color=ACCENT)
    axes[1].set_xticks(centres)
    axes[1].set_xticklabels([f"{c:.0f}°" for c in centres])
    axes[1].set_xlabel("orientation bin centre (unsigned, 0–180°)")
    axes[1].set_ylabel("sum of |∇I| votes")
    axes[1].set_title("Histogram of the orange cell (9 bins)", fontsize=13)
    save(fig, "cell_histogram.png")

    # 5. Voting example: one pixel theta = 65 deg, |g| = 10
    theta, g = 65.0, 10.0
    fig, ax = plt.subplots(figsize=(8, 3.6))
    votes = np.zeros(9)
    pos = theta / 20 - 0.5
    lo = int(np.floor(pos)); f = pos - lo
    votes[lo] += g * (1 - f); votes[lo + 1] += g * f
    colors = [HILITE if v > 0 else "#C9D3E6" for v in votes]
    ax.bar(centres, np.maximum(votes, 0.15), width=16, color=colors)
    for c, v in zip(centres, votes):
        if v > 0:
            ax.text(c, v + 0.2, f"{v:.1f}", ha="center", fontsize=13, color=HILITE, fontweight="bold")
    ax.axvline(theta, color="black", ls="--", lw=1.2)
    ax.text(theta + 1, 9.2, "θ = 65°", fontsize=12)
    ax.set_xticks(centres)
    ax.set_xticklabels([f"{c:.0f}°" for c in centres])
    ax.set_ylim(0, 10)
    ax.set_ylabel("vote")
    ax.set_title("One pixel, |∇I| = 10, θ = 65°  →  7.5 to the 70° bin, 2.5 to the 50° bin", fontsize=13)
    save(fig, "vote_example.png")

    # 5b. Pixel-by-pixel voting in the orange cell: theta and |grad| grids -> 9 bins
    vote_pixels(window, wmag, wang, hist, cy, cx, centres)

    # 6. Block normalization: 2x2 cells -> 36-D vector, before / after L2-Hys
    block = hist[cy:cy + 2, cx:cx + 2].reshape(-1)
    norm = l2hys(block)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    axes[0].bar(np.arange(36), block, color="#8C8C8C")
    axes[0].set_title("Raw block vector v (2×2 cells × 9 bins = 36 values)", fontsize=13)
    axes[1].bar(np.arange(36), norm, color=ACCENT)
    axes[1].axhline(0.2 / np.sqrt(np.sum(np.minimum(block / np.linalg.norm(block), 0.2) ** 2)),
                    color=HILITE, ls="--", lw=1.2)
    axes[1].set_title("After L2-Hys (normalize → clip at 0.2 → renormalize)", fontsize=13)
    for k in (9, 18, 27):
        for a in axes:
            a.axvline(k - 0.5, color="0.75", lw=1)
    axes[1].set_xticks([4, 13, 22, 31])
    axes[1].set_xticklabels(["cell 1", "cell 2", "cell 3", "cell 4"])
    save(fig, "block_norm.png")

    # 7. HOG glyphs (skimage) on the window and descriptor length check
    feat, glyph = hog(window, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                      block_norm="L2-Hys", visualize=True, channel_axis=-1)
    print("descriptor length for 64x128:", feat.size)   # expected 3780
    fig, axes = plt.subplots(1, 2, figsize=(6, 6))
    show(axes[0], window, "Window")
    show(axes[1], glyph, f"HOG ({feat.size} values)", cmap="gray",
         vmax=np.percentile(glyph, 99.5))
    save(fig, "hog_glyph.png")

    # 8. OpenCV's Dalal-Triggs people detector on the full photo (upscaled 2x: people are small)
    det = cv2.HOGDescriptor()
    det.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    scale = 2.0
    big = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    rects, weights = det.detectMultiScale(big, winStride=(8, 8), padding=(16, 16), scale=1.05)
    weights = np.asarray(weights).ravel()
    keep = []
    if len(rects):
        idx = cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], weights.tolist(), 0.3, 0.4)
        keep = np.array(idx).ravel().tolist()
    out = rgb.copy()
    for i in keep:
        rx, ry, rw, rh = (np.array(rects[i]) / scale).astype(int)
        cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (227, 108, 10), 3)
    print("detections after NMS:", len(keep))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.imshow(out)
    ax.axis("off")
    save(fig, "detection.png")


if __name__ == "__main__":
    main()
