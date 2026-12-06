"""Crop figures from the two reference papers into figures/paper/ (300 dpi PNG).

Clip rectangles are in PDF points (612 x 792 page), found from caption positions.
"""
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)

CROPS = {
    "Dalal-cvpr05.pdf": {
        "dalal_fig1_pipeline": (2, (55, 0, 557, 63)),
        "dalal_fig2_inria_samples": (3, (55, 36, 557, 120)),
        "dalal_fig3_det_curves": (4, (55, 22, 557, 225)),
        "dalal_fig4_parameter_study": (5, (55, 22, 557, 327)),
        "dalal_fig5_cell_block": (5, (313, 392, 555, 547)),
        "dalal_fig6_svm_weights": (6 + 2, (55, 36, 557, 172)),
    },
    "0734_viola.pdf": {
        "viola_fig1_rect_filters": (2, (315, 66, 555, 218)),
        "viola_fig5_positives": (4, (335, 225, 535, 329)),
        "viola_fig11_static_detections": (8, (75, 412, 545, 682)),
    },
}

for pdf, crops in CROPS.items():
    doc = pymupdf.open(ROOT / pdf)
    for name, (page_no, rect) in crops.items():
        pix = doc[page_no - 1].get_pixmap(dpi=300, clip=pymupdf.Rect(*rect))
        pix.save(OUT / f"{name}.png")
        print("wrote", OUT / f"{name}.png", pix.width, "x", pix.height)
