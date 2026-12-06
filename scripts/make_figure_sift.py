"""Figure for slide 1.4 (SIFT keypoints and pedestrians): figures/v2/sift_pedestrians.png

Run with the cv_hog env:
    python scripts/make_figure_sift.py

Measured on INRIA Person crops (Dataset/inria-person): the 64 x 128 window in the middle of each 96 x 160 crop,
enlarged 2x before detection as on slide 1.3, OpenCV's SIFT [Lowe, 2004] with its default settings.
  (a) SIFT keypoints of four pedestrian windows: their number follows the background texture (rock, grass),
      and they fall at different places on each person, so there is no fixed-length vector to classify;
  (b) HOG: the same 7 x 15 blocks (105 x 36 = 3780 values) for every window [Dalal & Triggs, 2005].
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as MF  # noqa: E402,F401  (sets the matplotlib style)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "v2"
PED = ROOT / "Dataset" / "inria-person" / "data_ped" / "pedestrians"
CROPS = ["crop001008a.png", "crop001108a.png", "crop001023a.png", "crop001151a.png"]
HOG_CROP = CROPS[3]
ORANGE, BLUE = "#E36C0A", "#2F5FB3"
UP = 2                                      # enlargement before SIFT (as on slide 1.3)


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def window(name):
    """The 64 x 128 window inside the 96 x 160 INRIA crop, enlarged UP times."""
    rgb = cv2.cvtColor(cv2.imread(str(PED / name)), cv2.COLOR_BGR2RGB)[16:144, 16:80]
    return cv2.resize(rgb, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)


def main():
    fig = plt.figure(figsize=(13, 4.8))
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 0.28, 1], wspace=0.06)
    counts = []
    for i, name in enumerate(CROPS):
        ax = fig.add_subplot(gs[0, i])
        rgb = window(name)
        kps = cv2.SIFT_create().detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        counts.append(len(kps))
        ax.imshow(rgb); off(ax)
        ax.scatter([k.pt[0] for k in kps], [k.pt[1] for k in kps], s=9, c=ORANGE, edgecolors="white",
                   linewidths=0.4)
        ax.set_xlim(-0.5, rgb.shape[1] - 0.5); ax.set_ylim(rgb.shape[0] - 0.5, -0.5)
        ax.set_title(f"{len(kps)} keypoints\n→ {len(kps)} × 128 values", fontsize=13)
        if i == 0:
            ax.text(0, -50, "(a) SIFT keypoints [Lowe, 2004]", fontsize=14, fontweight="bold", ha="left",
                    va="bottom")

    ax = fig.add_subplot(gs[0, 5])
    rgb = window(HOG_CROP)
    ax.imshow(rgb); off(ax)
    ax.set_xlim(-0.5, rgb.shape[1] - 0.5); ax.set_ylim(rgb.shape[0] - 0.5, -0.5)
    c = 8 * UP
    for i in range(9):
        ax.plot([i * c - 0.5] * 2, [-0.5, 16 * c - 0.5], color="white", lw=0.8)
    for j in range(17):
        ax.plot([-0.5, 8 * c - 0.5], [j * c - 0.5] * 2, color="white", lw=0.8)
    ax.add_patch(Rectangle((-0.5, -0.5), 2 * c, 2 * c, fill=False, ec=BLUE, lw=2.6))
    ax.set_title("105 blocks\n→ 3780 values", fontsize=13)
    ax.text(0, -50, "(b) HOG", fontsize=14, fontweight="bold", ha="left", va="bottom")

    for name, n in zip(CROPS, counts):
        print(name, n, "keypoints")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "sift_pedestrians.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "sift_pedestrians.png")


if __name__ == "__main__":
    main()
