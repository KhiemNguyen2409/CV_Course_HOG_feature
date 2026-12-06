"""Build demo/HOG_demo.ipynb (run: python scripts/build_notebook.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# HOG step by step on a real HCMUT photo\n"
       "Live demo for the HOG presentation (Computer Vision course, HCMUT).\n\n"
       "Steps follow Dalal & Triggs (CVPR 2005): gradients → cell histograms → block "
       "normalization → descriptor → linear SVM detector.\n\n"
       "Kernel: conda env `cv_hog`."),
    code("from pathlib import Path\n"
         "import cv2, numpy as np, matplotlib.pyplot as plt\n"
         "from skimage.feature import hog\n"
         "from ipywidgets import interact, IntSlider\n"
         "plt.rcParams['figure.dpi'] = 110\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'demo' else Path.cwd()\n"
         "PHOTO = ROOT / 'Dataset' / '001119.jpg'   # replace with any campus photo\n"
         "bgr = cv2.imread(str(PHOTO)); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)\n"
         "plt.figure(figsize=(10, 6)); plt.imshow(rgb); plt.axis('off'); plt.title(PHOTO.name);"),
    md("## 1. Pick one person → 64×128 detection window\n"
       "Dalal's window keeps about 16 px of margin around the person (§6.5)."),
    code("x, y, w, h = 504, 226, 90, 180          # (x, y, w, h) in the photo, aspect 1:2\n"
         "window = cv2.resize(rgb[y:y+h, x:x+w], (64, 128), interpolation=cv2.INTER_AREA)\n"
         "gray = cv2.cvtColor(window, cv2.COLOR_RGB2GRAY).astype(float)\n"
         "plt.imshow(window); plt.title('64×128 window'); plt.axis('off');"),
    md("## 2. Gradients with the centred mask [−1, 0, 1] (no smoothing)\n"
       "$G_x = I(x+1,y) - I(x-1,y)$, $G_y = I(x,y+1) - I(x,y-1)$, "
       "$|\\nabla I| = \\sqrt{G_x^2 + G_y^2}$, $\\theta = \\operatorname{atan2}(G_y, G_x) \\bmod 180°$"),
    code("def gradients(g):\n"
         "    gx = np.zeros_like(g); gy = np.zeros_like(g)\n"
         "    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]\n"
         "    gy[1:-1, :] = g[2:, :] - g[:-2, :]\n"
         "    return gx, gy, np.hypot(gx, gy), np.rad2deg(np.arctan2(gy, gx)) % 180\n"
         "gx, gy, mag, ang = gradients(gray)\n"
         "fig, ax = plt.subplots(1, 4, figsize=(10, 5))\n"
         "for a, img, t, cm in zip(ax, [window, gx, gy, mag], ['input', 'Gx', 'Gy', '|∇I|'],\n"
         "                         [None, 'RdBu_r', 'RdBu_r', 'gray_r']):\n"
         "    a.imshow(img, cmap=cm); a.set_title(t); a.axis('off')"),
    md("## 3. One cell = one histogram (9 bins over 0–180°)\n"
       "Each pixel votes with its magnitude, split linearly between the two nearest bin centres."),
    code("def cell_hist(mag, ang, cy, cx, cell=8, bins=9):\n"
         "    width = 180 / bins\n"
         "    m = mag[cy*cell:(cy+1)*cell, cx*cell:(cx+1)*cell].ravel()\n"
         "    a = ang[cy*cell:(cy+1)*cell, cx*cell:(cx+1)*cell].ravel()\n"
         "    pos = a / width - 0.5; lo = np.floor(pos).astype(int); f = pos - lo\n"
         "    hist = np.zeros(bins)\n"
         "    np.add.at(hist, lo % bins, m * (1 - f)); np.add.at(hist, (lo + 1) % bins, m * f)\n"
         "    return hist\n"
         "\n"
         "@interact(cy=IntSlider(3, 0, 15), cx=IntSlider(3, 0, 7))\n"
         "def show_cell(cy, cx):\n"
         "    fig, ax = plt.subplots(1, 2, figsize=(9, 4.5), gridspec_kw={'width_ratios': [1, 2]})\n"
         "    ax[0].imshow(window); ax[0].add_patch(plt.Rectangle((cx*8-.5, cy*8-.5), 8, 8, fill=False, ec='orange', lw=3))\n"
         "    ax[0].axis('off')\n"
         "    centres = (np.arange(9) + .5) * 20\n"
         "    ax[1].bar(centres, cell_hist(mag, ang, cy, cx), width=16)\n"
         "    ax[1].set_xticks(centres); ax[1].set_xlabel('orientation (deg)'); ax[1].set_title(f'cell ({cy}, {cx})')"),
    md("## 4. Block normalization: L2-Hys\n"
       "$v \\leftarrow v / \\sqrt{\\|v\\|_2^2 + \\varepsilon^2}$, clip at 0.2, renormalize. "
       "Try the same block on a darker copy of the image: after normalization it is almost identical."),
    code("def l2hys(v, eps=1e-5):\n"
         "    v = v / np.sqrt((v**2).sum() + eps**2); v = np.minimum(v, 0.2)\n"
         "    return v / np.sqrt((v**2).sum() + eps**2)\n"
         "block = np.concatenate([cell_hist(mag, ang, cy, cx) for cy in (3, 4) for cx in (3, 4)])\n"
         "_, _, mag_dark, ang_dark = gradients(gray * 0.4)          # same scene, 40% brightness\n"
         "block_dark = np.concatenate([cell_hist(mag_dark, ang_dark, cy, cx) for cy in (3, 4) for cx in (3, 4)])\n"
         "fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)\n"
         "ax[0].bar(np.arange(36) - .2, block, .4, label='original'); ax[0].bar(np.arange(36) + .2, block_dark, .4, label='40% brightness')\n"
         "ax[0].legend(); ax[0].set_title('raw block vector')\n"
         "ax[1].bar(np.arange(36) - .2, l2hys(block), .4); ax[1].bar(np.arange(36) + .2, l2hys(block_dark), .4)\n"
         "ax[1].set_title('after L2-Hys: illumination change removed');"),
    md("## 5. The whole descriptor (scikit-image) — play with cell size and bins\n"
       "Default (Dalal): 8×8 cells, 2×2 blocks, 9 bins → **3780** values for 64×128."),
    code("@interact(cell=IntSlider(8, 4, 16, 2), bins=IntSlider(9, 3, 18))\n"
         "def show_hog(cell, bins):\n"
         "    feat, vis = hog(window, orientations=bins, pixels_per_cell=(cell, cell), cells_per_block=(2, 2),\n"
         "                    block_norm='L2-Hys', visualize=True, channel_axis=-1)\n"
         "    fig, ax = plt.subplots(1, 2, figsize=(6, 5))\n"
         "    ax[0].imshow(window); ax[0].axis('off')\n"
         "    ax[1].imshow(vis, cmap='gray'); ax[1].axis('off'); ax[1].set_title(f'{feat.size} values')"),
    md("## 6. HOG + linear SVM detector on the full photo\n"
       "OpenCV ships a linear SVM trained on INRIA with Dalal's default HOG parameters. "
       "People in this photo are small and seen from above, so we upscale 2× first. "
       "Discussion: which people are missed, and why? (INRIA photos are eye-level and upright.)"),
    code("det = cv2.HOGDescriptor()\n"
         "det.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())\n"
         "print('descriptor size:', det.getDescriptorSize())   # 3780\n"
         "scale = 2.0\n"
         "big = cv2.resize(bgr, None, fx=scale, fy=scale)\n"
         "rects, weights = det.detectMultiScale(big, winStride=(8, 8), padding=(16, 16), scale=1.05)\n"
         "keep = cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], np.ravel(weights).tolist(), 0.3, 0.4)\n"
         "out = rgb.copy()\n"
         "for i in np.ravel(keep):\n"
         "    rx, ry, rw, rh = (np.array(rects[i]) / scale).astype(int)\n"
         "    cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (255, 120, 0), 3)\n"
         "plt.figure(figsize=(12, 7)); plt.imshow(out); plt.axis('off'); plt.title(f'{len(np.ravel(keep))} detections');"),
    md("## 7. Bonus: INRIA samples\n"
       "The dataset Dalal built because MIT was too easy (`Dataset/inria-person`)."),
    code("import random\n"
         "pos = sorted((ROOT / 'Dataset/inria-person/data_ped/pedestrians').glob('*.png'))\n"
         "random.seed(0); pick = random.sample(pos, 10)\n"
         "fig, ax = plt.subplots(1, 10, figsize=(14, 3.5))\n"
         "for a, p in zip(ax, pick):\n"
         "    a.imshow(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)); a.axis('off')\n"
         "print(len(pos), 'positive crops')"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (cv_hog)", "language": "python"}
(ROOT / "demo").mkdir(exist_ok=True)
nbf.write(nb, ROOT / "demo" / "HOG_demo.ipynb")
print("wrote demo/HOG_demo.ipynb")
