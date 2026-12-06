"""Build demo/HOG_svm_demo.ipynb (run: python scripts/build_notebook_svm.py).

HOG from scratch (NumPy) + our own linear SVM trained on INRIA Person + sliding-window
detection, compared with OpenCV's HOGDescriptor. Execute with:
    jupyter nbconvert --to notebook --execute --inplace demo/HOG_svm_demo.ipynb
"""
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()


def md(s):
    return nbf.v4.new_markdown_cell(dedent(s).strip())


def code(s):
    return nbf.v4.new_code_cell(dedent(s).strip())


nb.cells = [
    # ------------------------------------------------------------------ title
    md(r"""
    # HOG + linear SVM from scratch: pedestrian detection
    Companion notebook for the HOG presentation (Computer Vision course, HCMUT).

    We re-implement the descriptor of [Dalal & Triggs, 2005] in NumPy, train a linear SVM on the
    INRIA Person data, run a sliding-window detector on a campus photo, and compare everything with
    OpenCV's `cv2.HOGDescriptor` and scikit-image's `hog`.

    1. Choose an image and parameters
    2. HOG from scratch (gradients, cell histograms, L2-Hys blocks, descriptor, glyph, check against scikit-image)
    3. Linear SVM classification on INRIA Person (with one round of hard-negative mining)
    4. Detection with our HOG + our SVM (image pyramid, sliding window, NMS)
    5. The same with OpenCV
    6. Summary

    Kernel: conda env `cv_hog` (OpenCV < 5, scikit-image, scikit-learn). *Run All* takes a few minutes on a laptop.
    """),

    # ------------------------------------------------------------------ 1. config
    md(r"""
    ## 1. Choose an image and parameters
    All settings live in the next cell. The defaults are the ones of [Dalal & Triggs, 2005]:
    8×8-pixel cells, 9 unsigned orientation bins over 0–180°, blocks of 2×2 cells moved by one cell,
    a 64×128 detection window, L2-Hys block normalization (clip at 0.2) and a soft linear SVM with $C = 0.01$.
    `UPSCALE` enlarges the photo before detection; use it when the people are smaller than the 64×128 window.
    """),
    code(r"""
    import time, re, hashlib
    from collections import Counter
    from pathlib import Path
    import numpy as np, cv2, matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from PIL import Image
    from skimage.feature import hog as sk_hog
    from sklearn.svm import LinearSVC

    T_START = time.time()
    plt.rcParams['figure.dpi'] = 100
    ROOT = Path.cwd().parent if Path.cwd().name == 'demo' else Path.cwd()
    IMG_EXT = {'.jpg', '.jpeg', '.png'}

    # available photos: the two campus photos in Dataset/ + anything in images/campus/
    PHOTOS = [ROOT / 'Dataset' / '001119.jpg', ROOT / 'Dataset' / '001358.jpg']
    if (ROOT / 'images' / 'campus').is_dir():
        PHOTOS += sorted(p for p in (ROOT / 'images' / 'campus').iterdir() if p.suffix.lower() in IMG_EXT)
    for i, p in enumerate(PHOTOS):
        print(i, p.relative_to(ROOT))

    # ---------------- configuration ----------------
    IMAGE        = PHOTOS[0]    # any photo listed above
    CELL         = 8            # cell size in pixels (c)
    BINS         = 9            # orientation bins over 0-180 deg (K)
    BLOCK        = 2            # block size in cells (b x b cells)
    BSTRIDE      = 1            # block stride in cells (s)
    WIN_W, WIN_H = 64, 128      # detection window (pixels)
    EPS, CLIP    = 1e-5, 0.2    # L2-Hys: epsilon and clipping value
    SVM_C        = 0.01         # soft linear SVM [Dalal & Triggs, 2005, Sec. 6.6]
    THRESHOLD    = None         # detection threshold on the SVM score w.x + b; None = value at 1e-4 FPPW (Sec. 3)
    SCALE_STEP   = 1.05         # image pyramid: ratio between two levels
    UPSCALE      = 1.0          # enlarge the photo before detection (1.0 = original size)
    NMS_IOU      = 0.3          # non-maximum suppression: max overlap (IoU) between kept boxes
    GLYPH_REGION = (120, 40, 480, 240)   # x, y, w, h of the zoomed HOG-glyph panel (Section 2.5)
    SEED         = 0
    # ------------------------------------------------
    assert WIN_W % CELL == 0 and WIN_H % CELL == 0, 'the window must be a whole number of cells'
    rng = np.random.default_rng(SEED)

    def read_rgb(path):
        return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    img = read_rgb(IMAGE)
    plt.figure(figsize=(11, 6.4)); plt.imshow(img); plt.axis('off')
    plt.title(f'{IMAGE.name}  ({img.shape[1]} x {img.shape[0]} px)');
    """),

    # ------------------------------------------------------------------ 2. HOG
    md(r"""
    ## 2. HOG from scratch (NumPy)
    The chain of [Dalal & Triggs, 2005]: gradients → weighted orientation votes in cells →
    contrast normalization over overlapping blocks → concatenation into one vector per window.

    Implementation choice for speed: the cell histograms and the normalized blocks are computed **once per
    image** (or once per pyramid level). The descriptor of any window is then just a slice of this block grid,
    so thousands of windows cost almost nothing extra.

    ### 2.1 Gradients
    Centred mask $[-1, 0, 1]$ without smoothing ($\sigma = 0$), the best choice in the paper:

    $$G_x(x,y) = I(x+1,y) - I(x-1,y), \qquad G_y(x,y) = I(x,y+1) - I(x,y-1)$$

    $$|\nabla I| = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \operatorname{atan2}(G_y, G_x) \bmod 180^\circ$$

    - $I(x,y)$: intensity at column $x$, row $y$. For a colour image the gradient is computed in each of R, G, B
      and the channel with the largest $|\nabla I|$ is kept [Dalal & Triggs, 2005].
    - $G_x, G_y$: horizontal and vertical derivatives; $|\nabla I|$: gradient magnitude (edge strength).
    - $\theta \in [0^\circ, 180^\circ)$: **unsigned** orientation; a dark-to-bright and a bright-to-dark edge
      with the same direction get the same $\theta$.
    """),
    code(r"""
    def gradients(im):
        # centred [-1, 0, 1] derivatives; for colour keep the channel with the largest magnitude
        f = im.astype(np.float64)
        if f.ndim == 2:
            f = f[..., None]
        gx = np.zeros_like(f); gy = np.zeros_like(f)
        gx[:, 1:-1] = f[:, 2:] - f[:, :-2]
        gy[1:-1, :] = f[2:, :] - f[:-2, :]
        mag = np.hypot(gx, gy)
        k = mag.argmax(axis=2)[..., None]
        gx, gy, mag = (np.take_along_axis(a, k, 2)[..., 0] for a in (gx, gy, mag))
        ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
        return gx, gy, mag, ang

    gx, gy, mag, ang = gradients(img)
    lim, mlim = np.percentile(np.abs(gx), 99), np.percentile(mag, 99)
    theta = np.ma.masked_where(mag < np.percentile(mag, 60), ang)      # hide flat regions
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.8))
    for a, (m, t, cm, lo, hi) in zip(ax.ravel(), [
            (gx, '$G_x$', 'RdBu_r', -lim, lim), (gy, '$G_y$', 'RdBu_r', -lim, lim),
            (mag, r'$|\nabla I|$', 'gray_r', 0, mlim),
            (theta, r'$\theta$ (deg), shown where $|\nabla I|$ is in the top 40%', 'twilight', 0, 180)]):
        h = a.imshow(m, cmap=cm, vmin=lo, vmax=hi); a.set_title(t); a.axis('off')
        fig.colorbar(h, ax=a, fraction=0.025)
    fig.tight_layout()
    """),

    md(r"""
    ### 2.2 Cell histograms (orientation voting)
    The window is divided into cells of $c \times c$ pixels ($c = 8$). Each cell has a histogram of $K = 9$ bins
    of width $w = 180^\circ / K = 20^\circ$ with centres $c_k = (k + 0.5)\,w$, $k = 0,\dots,K-1$
    (10°, 30°, …, 170°). Every pixel votes with its magnitude, split linearly between the two nearest bin centres:

    $$j = \left\lfloor \frac{\theta}{w} - \frac{1}{2} \right\rfloor, \qquad
    f = \frac{\theta - c_j}{w}, \qquad
    h_{j} \mathrel{+}= |\nabla I|\,(1 - f), \qquad h_{j+1} \mathrel{+}= |\nabla I|\, f$$

    - $j$: lower neighbouring bin, $f \in [0, 1)$: fractional distance to its centre, $h_k$: value of bin $k$.
    - Indices are taken modulo $K$, so 175° votes into the 170° bin and the 10° bin (0° and 180° are the same orientation).

    All cells of the image are filled in one `np.bincount` call.
    """),
    code(r"""
    def cell_histograms(mag, ang, cell=CELL, bins=BINS, interp=True):
        # histograms of all cells at once -> array (n_cells_y, n_cells_x, bins)
        ncy, ncx = mag.shape[0] // cell, mag.shape[1] // cell
        m = mag[:ncy * cell, :ncx * cell].ravel()
        a = ang[:ncy * cell, :ncx * cell].ravel()
        cy, cx = np.arange(ncy * cell) // cell, np.arange(ncx * cell) // cell
        base = ((cy[:, None] * ncx + cx[None, :]) * bins).ravel()    # index of bin 0 of each pixel's cell
        w = 180.0 / bins
        if interp:                      # linear interpolation between the two nearest bin centres
            pos = a / w - 0.5
            j = np.floor(pos).astype(int); f = pos - j
            idx = np.r_[base + j % bins, base + (j + 1) % bins]
            votes = np.r_[m * (1 - f), m * f]
        else:                           # hard binning (what scikit-image does)
            idx = base + np.minimum((a / w).astype(int), bins - 1)
            votes = m
        return np.bincount(idx, votes, minlength=ncy * ncx * bins).reshape(ncy, ncx, bins)

    # example window: one INRIA person crop (96x160 with a 16-px margin -> central 64x128)
    EX = read_rgb(ROOT / 'Dataset/inria-person/data_ped/pedestrians/crop001001a.png')
    win = EX[16:16 + WIN_H, 16:16 + WIN_W]
    wgx, wgy, wmag, wang = gradients(win)
    Hwin = cell_histograms(wmag, wang)
    CY, CX = 6, 2                                   # a cell on the left contour of the body
    ys, xs = slice(CY * CELL, (CY + 1) * CELL), slice(CX * CELL, (CX + 1) * CELL)
    print('window cells:', Hwin.shape[:2], '| histogram of cell', (CY, CX), '=', Hwin[CY, CX].round(1))
    print('sum of votes =', Hwin[CY, CX].sum().round(3), '| sum of magnitudes in the cell =', wmag[ys, xs].sum().round(3))

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={'width_ratios': [1, 1.6, 2.2]})
    ax[0].imshow(win); ax[0].axis('off'); ax[0].set_title('64x128 window')
    ax[0].add_patch(plt.Rectangle((CX * CELL - .5, CY * CELL - .5), CELL, CELL, fill=False, ec='orange', lw=2))
    ax[1].imshow(win[ys, xs]); ax[1].axis('off'); ax[1].set_title(f'cell {(CY, CX)}: gradient of each pixel')
    Y, X = np.mgrid[0:CELL, 0:CELL]
    ax[1].quiver(X, Y, wgx[ys, xs], wgy[ys, xs], color='orange', angles='xy', scale_units='xy',
                 scale=wmag[ys, xs].max() / 1.2, width=0.012)
    centres = (np.arange(BINS) + 0.5) * 180 / BINS
    ax[2].bar(centres, Hwin[CY, CX], width=0.8 * 180 / BINS, color='tab:blue')
    ax[2].set_xticks(centres); ax[2].set_xlabel(r'bin centre $c_k$ (deg)'); ax[2].set_ylabel('sum of votes')
    ax[2].set_title(f'histogram of cell {(CY, CX)} ({BINS} bins)')
    fig.tight_layout()
    """),

    md(r"""
    ### 2.3 Block normalization (L2-Hys)
    Neighbouring $b \times b$ cells ($b = 2$) form a block; blocks overlap (stride $s = 1$ cell), so every cell
    is normalized several times, each time relative to a different neighbourhood. With $v$ the concatenation of the
    $b^2 K = 36$ histogram values of one block:

    $$v \leftarrow \frac{v}{\sqrt{\|v\|_2^2 + \varepsilon^2}}, \qquad
    v_i \leftarrow \min(v_i,\ 0.2), \qquad
    v \leftarrow \frac{v}{\sqrt{\|v\|_2^2 + \varepsilon^2}}$$

    - $\|v\|_2$: Euclidean norm of the block vector; $\varepsilon$: small constant that avoids division by zero.
    - Clipping at 0.2 limits the influence of a few very strong gradients; the final step renormalizes [Dalal & Triggs, 2005].

    The plot below takes one block of the example window and the same block of a copy with half the contrast:
    the raw votes differ by a factor of two, the normalized vectors are the same (up to the tiny $\varepsilon$).
    """),
    code(r"""
    def l2hys(v, eps=EPS, clip=CLIP):
        v = v / np.sqrt((v ** 2).sum(-1, keepdims=True) + eps ** 2)
        v = np.minimum(v, clip)
        return v / np.sqrt((v ** 2).sum(-1, keepdims=True) + eps ** 2)

    def block_grid(H, block=BLOCK, stride=BSTRIDE):
        # all normalized blocks of an image -> array (n_blocks_y, n_blocks_x, block*block*bins)
        ncy, ncx, K = H.shape
        nby, nbx = (ncy - block) // stride + 1, (ncx - block) // stride + 1
        B = np.empty((nby, nbx, block, block, K))
        for dy in range(block):
            for dx in range(block):
                B[:, :, dy, dx] = H[dy:dy + stride * (nby - 1) + 1:stride, dx:dx + stride * (nbx - 1) + 1:stride]
        return l2hys(B.reshape(nby, nbx, -1))

    def hog_grid(im, interp=True):
        # gradients -> cell histograms -> normalized block grid, for a whole image
        _, _, m, a = gradients(im)
        return block_grid(cell_histograms(m, a, interp=interp))

    NBY = (WIN_H // CELL - BLOCK) // BSTRIDE + 1     # blocks per window, vertically
    NBX = (WIN_W // CELL - BLOCK) // BSTRIDE + 1     # blocks per window, horizontally
    STEP = BSTRIDE * CELL                            # window positions lie on the block grid: 8 px by default

    def window_descriptor(B, by, bx):
        # descriptor of the window whose top-left block is (by, bx): a slice of the block grid
        return B[by:by + NBY, bx:bx + NBX].ravel()

    raw = np.concatenate([Hwin[CY + dy, CX + dx] for dy in range(BLOCK) for dx in range(BLOCK)])
    _, _, m2, a2 = gradients(win * 0.5)
    H2 = cell_histograms(m2, a2)
    raw2 = np.concatenate([H2[CY + dy, CX + dx] for dy in range(BLOCK) for dx in range(BLOCK)])
    print('max |difference| after L2-Hys:', np.abs(l2hys(raw) - l2hys(raw2)).max())
    n = raw.size; i = np.arange(n)
    fig, ax = plt.subplots(2, 1, figsize=(12, 4.6), sharex=True)
    ax[0].bar(i - .2, raw, .4, label='original'); ax[0].bar(i + .2, raw2, .4, label='half contrast')
    ax[0].set_title(f'raw block vector v ({BLOCK}x{BLOCK} cells x {BINS} bins = {n} values)'); ax[0].legend()
    ax[1].bar(i - .2, l2hys(raw), .4); ax[1].bar(i + .2, l2hys(raw2), .4)
    ax[1].axhline(CLIP, color='k', lw=.8, ls='--'); ax[1].set_title('after L2-Hys (dashed line: clip value)')
    ax[1].set_xlabel('index in the block vector'); fig.tight_layout()
    """),

    md(r"""
    ### 2.4 Descriptor length
    For a $W \times H$ window, cell size $c$, block size $b$ (cells), block stride $s$ (cells) and $K$ bins:

    $$n_x = \frac{W/c - b}{s} + 1, \qquad n_y = \frac{H/c - b}{s} + 1, \qquad
    D = n_x \cdot n_y \cdot b^2 \cdot K$$

    With the defaults: $n_x = (64/8 - 2)/1 + 1 = 7$, $n_y = (128/8 - 2)/1 + 1 = 15$,
    $D = 7 \cdot 15 \cdot 4 \cdot 9 = 3780$.
    """),
    code(r"""
    x_win = window_descriptor(hog_grid(win), 0, 0)
    D_EXPECTED = NBX * NBY * BLOCK * BLOCK * BINS
    print(f'blocks per window: {NBX} x {NBY}, values per block: {BLOCK * BLOCK * BINS}')
    print(f'D = {NBX} x {NBY} x {BLOCK}^2 x {BINS} = {D_EXPECTED};  computed descriptor length = {x_win.size}')
    assert x_win.size == D_EXPECTED
    """),

    md(r"""
    ### 2.5 HOG glyph
    Each cell is drawn as a star of $K$ line segments. A segment is drawn **along the edge**, i.e. perpendicular to the
    gradient direction $c_k$ of its bin, with a length proportional to the bin value $h_k$.
    Below: the example window, the whole photo, and a zoom on `GLYPH_REGION` (dashed box).
    """),
    code(r"""
    def draw_glyph(ax, H, cell=CELL, color='w', lw=1.0, norm=None):
        ncy, ncx, K = H.shape
        norm = norm or H.max()
        th = np.deg2rad((np.arange(K) + 0.5) * 180 / K)          # gradient direction of each bin centre
        ex, ey = -np.sin(th), np.cos(th)                           # edge direction (gradient rotated by 90 deg)
        yc, xc = (np.mgrid[0:ncy, 0:ncx] + 0.5) * cell - 0.5       # cell centres in pixel coordinates
        L = 0.5 * cell * np.clip(H / norm, 0, 1)                   # half length of each segment
        x0, x1 = xc[..., None] - L * ex, xc[..., None] + L * ex
        y0, y1 = yc[..., None] - L * ey, yc[..., None] + L * ey
        segs = np.stack([np.stack([x0, y0], -1), np.stack([x1, y1], -1)], -2).reshape(-1, 2, 2)
        keep = L.ravel() > 0.02 * cell
        ax.add_collection(LineCollection(segs[keep], colors=color, linewidths=lw))
        ax.set_xlim(-0.5, ncx * cell - 0.5); ax.set_ylim(ncy * cell - 0.5, -0.5); ax.set_aspect('equal')

    fig, ax = plt.subplots(1, 2, figsize=(5.5, 5.2))
    ax[0].imshow(win); ax[0].set_title('window')
    ax[1].imshow(np.zeros(win.shape[:2]), cmap='gray'); draw_glyph(ax[1], Hwin, lw=1.2); ax[1].set_title('HOG glyph')
    for a in ax: a.axis('off')

    Himg = cell_histograms(mag, ang)
    norm = np.percentile(Himg, 99.5)
    fig, ax = plt.subplots(figsize=(13, 7.6))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cmap='gray', alpha=0.45)
    draw_glyph(ax, Himg, color='#d62728', lw=0.6, norm=norm)
    x, y, w, h = GLYPH_REGION
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec='k', lw=1.5, ls='--'))
    ax.axis('off'); ax.set_title(f'HOG glyph of {IMAGE.name}: {Himg.shape[1]} x {Himg.shape[0]} cells of {CELL}x{CELL} px');

    cy0, cx0 = y // CELL, x // CELL                  # zoom on GLYPH_REGION (dashed box), on black
    Hz = Himg[cy0:cy0 + h // CELL, cx0:cx0 + w // CELL]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    ax[0].imshow(img[cy0 * CELL:(cy0 + Hz.shape[0]) * CELL, cx0 * CELL:(cx0 + Hz.shape[1]) * CELL])
    ax[1].imshow(np.zeros((Hz.shape[0] * CELL, Hz.shape[1] * CELL)), cmap='gray'); draw_glyph(ax[1], Hz, lw=0.9, norm=norm)
    ax[0].set_title('region (dashed box)'); ax[1].set_title('its HOG glyph')
    for a in ax: a.axis('off')
    fig.tight_layout()
    """),

    md(r"""
    ### 2.6 Check against scikit-image
    `skimage.feature.hog` uses the same $[-1, 0, 1]$ gradients, the same colour rule (channel with the largest
    magnitude) and the same L2-Hys block normalization, but **hard** orientation binning: a pixel votes only into the
    bin that contains $\theta$. It also averages instead of summing the votes in a cell, a constant factor that block
    normalization removes (up to the tiny $\varepsilon$). So our hard-binning variant should match it to rounding
    error, and our default (linear interpolation) should differ a little.
    """),
    code(r"""
    if BSTRIDE == 1 and CLIP == 0.2:          # scikit-image always uses stride 1 cell and clip 0.2
        x_sk = sk_hog(win, orientations=BINS, pixels_per_cell=(CELL, CELL), cells_per_block=(BLOCK, BLOCK),
                      block_norm='L2-Hys', channel_axis=-1)
        x_hard = window_descriptor(hog_grid(win, interp=False), 0, 0)
        SK_DIFF_HARD = np.abs(x_hard - x_sk).max()
        SK_DIFF_INTERP = np.abs(x_win - x_sk).max()
        SK_CORR = np.corrcoef(x_win, x_sk)[0, 1]
        print(f'length: ours {x_win.size}, scikit-image {x_sk.size}')
        print(f'max |ours (hard binning)   - skimage| = {SK_DIFF_HARD:.2e}')
        print(f'max |ours (interpolation)  - skimage| = {SK_DIFF_INTERP:.3f}   (correlation {SK_CORR:.4f})')
    else:
        SK_DIFF_HARD = SK_DIFF_INTERP = SK_CORR = float('nan')
        print('scikit-image comparison skipped (needs block stride 1 and clip 0.2)')
    """),

    # ------------------------------------------------------------------ 3. SVM
    md(r"""
    ## 3. Linear SVM classification on INRIA Person
    A window with descriptor $x \in \mathbb{R}^{D}$ is classified by the sign of the linear score

    $$f(x) = w^\top x + b,$$

    where $w \in \mathbb{R}^D$ (one weight per descriptor value) and the bias $b$ are learned by a soft-margin linear SVM:

    $$\min_{w,b}\ \tfrac{1}{2}\|w\|^2 + C \sum_i \max\bigl(0,\ 1 - y_i (w^\top x_i + b)\bigr)$$

    with labels $y_i = +1$ (person) or $-1$ (background) and $C = 0.01$ [Dalal & Triggs, 2005]. Here we use
    scikit-learn's `LinearSVC` with the hinge loss.

    **Data.** `Dataset/inria-person` (Hugging Face mirror `marcelarosalesj/inria-person`) has two folders:
    `pedestrians/` with 96×160 person crops (the 64×128 window plus a 16-pixel margin) and `no_pedestrians/`
    with person-free photos. The paper used 1239 person crops plus their left-right reflections and 12180 random
    windows from 1218 person-free photos, followed by a search for hard negatives [Dalal & Triggs, 2005].
    The cell below inspects the mirror.
    """),
    code(r"""
    DATA = ROOT / 'Dataset' / 'inria-person' / 'data_ped'
    pos_files = sorted((DATA / 'pedestrians').glob('*.png'))
    neg_files = sorted(p for p in (DATA / 'no_pedestrians').iterdir() if p.suffix.lower() in IMG_EXT)
    print(f'{len(pos_files)} person crops, sizes (w, h):', Counter(Image.open(p).size for p in pos_files).most_common(3))
    print(f'{len(neg_files)} person-free photos, most common sizes:', Counter(Image.open(p).size for p in neg_files).most_common(4))

    # the mirror already contains some left-right reflections: keep one copy of each crop
    crops, seen = [], set()
    for p in pos_files:
        im = read_rgb(p)
        key = min(hashlib.md5(im.tobytes()).hexdigest(), hashlib.md5(im[:, ::-1].copy().tobytes()).hexdigest())
        if key not in seen:
            seen.add(key); crops.append((p, im))
    print(f'{len(pos_files) - len(crops)} files are exact mirror images of another file -> {len(crops)} distinct crops')

    # train/test split by source photo (crops of the same photo stay on the same side)
    source = lambda p: re.sub(r'[a-z]?\.png$', '', p.name)
    groups = sorted({source(p) for p, _ in crops})
    test_groups = set(rng.choice(groups, int(0.2 * len(groups)), replace=False))
    perm = rng.permutation(len(neg_files)); n_te = int(0.2 * len(neg_files))
    neg_te, neg_tr = [neg_files[i] for i in perm[:n_te]], [neg_files[i] for i in perm[n_te:]]
    print(f'source photos of the crops: {len(groups)} ({len(groups) - len(test_groups)} train / {len(test_groups)} test)')
    print(f'person-free photos: {len(neg_tr)} train / {len(neg_te)} test')
    """),

    md(r"""
    **Features.** Positives: the descriptor of the central 64×128 window of each crop, computed on the whole crop
    so that border gradients see their real neighbours (as in detection), plus its left-right reflection for training.
    Negatives: 10 random windows per person-free photo, at random scales (two pyramid levels per photo,
    five windows per level, each a slice of the level's block grid).
    """),
    code(r"""
    N_NEG_PER_IMG = 10
    OFF = 16 // STEP                 # block-grid offset of the central window inside a 96x160 crop
    M0 = 16 - OFF * STEP             # pixels to drop so that the window starts on the grid (0 by default)

    def pos_descriptor(crop):
        return window_descriptor(hog_grid(crop[M0:, M0:]), OFF, OFF)

    def random_windows(path, n, keep_pixels=False):
        im = read_rgb(path); feats, pix = [], []
        smax = min(im.shape[0] / WIN_H, im.shape[1] / WIN_W)
        for level in range(2):
            s = rng.uniform(min(1.0, smax), smax)
            size = (max(WIN_W, round(im.shape[1] / s)), max(WIN_H, round(im.shape[0] / s)))
            lv = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
            B = hog_grid(lv)
            for _ in range(n // 2):
                by, bx = rng.integers(0, B.shape[0] - NBY + 1), rng.integers(0, B.shape[1] - NBX + 1)
                feats.append(window_descriptor(B, by, bx).astype(np.float32))
                if keep_pixels:
                    pix.append(lv[by * STEP:by * STEP + WIN_H, bx * STEP:bx * STEP + WIN_W])
        return feats, pix

    t0 = time.time()
    Xp_tr, Xp_te, Pp_te, mag_sum = [], [], [], 0
    for p, im in crops:
        if source(p) in test_groups:
            Xp_te.append(pos_descriptor(im)); Pp_te.append(im[16:16 + WIN_H, 16:16 + WIN_W])
        else:
            Xp_tr += [pos_descriptor(im), pos_descriptor(im[:, ::-1])]
            mag_sum = mag_sum + gradients(im)[2][16:16 + WIN_H, 16:16 + WIN_W]
    Xn_tr, Xn_te, Pn_te = [], [], []
    for p in neg_tr:
        Xn_tr += random_windows(p, N_NEG_PER_IMG)[0]
    for p in neg_te:
        f, px = random_windows(p, N_NEG_PER_IMG, keep_pixels=True); Xn_te += f; Pn_te += px

    X_tr = np.vstack([Xp_tr, Xn_tr]).astype(np.float32); y_tr = np.r_[np.ones(len(Xp_tr)), -np.ones(len(Xn_tr))]
    X_te = np.vstack([Xp_te, Xn_te]).astype(np.float32); y_te = np.r_[np.ones(len(Xp_te)), -np.ones(len(Xn_te))]
    P_te = Pp_te + Pn_te
    N_TRAIN_POS, N_TRAIN_NEG, N_TEST_POS, N_TEST_NEG = len(Xp_tr), len(Xn_tr), len(Xp_te), len(Xn_te)
    print(f'train: {N_TRAIN_POS} positives (with reflections) + {N_TRAIN_NEG} negatives, D = {X_tr.shape[1]}')
    print(f'test : {N_TEST_POS} positives + {N_TEST_NEG} negatives   ({time.time() - t0:.1f} s)')
    """),

    md(r"""
    **Training and test accuracy.** Accuracy is measured on the held-out windows with the threshold $f(x) > 0$.
    Because negatives outnumber positives, we also report the detection rate (positives found) and the false
    positive rate (negatives accepted).
    """),
    code(r"""
    def train_svm(X, y):
        t0 = time.time()
        m = LinearSVC(C=SVM_C, loss='hinge', max_iter=20000).fit(X, y)
        print(f'LinearSVC trained on {len(y)} windows in {time.time() - t0:.1f} s')
        return m

    def evaluate(model, name):
        s = model.decision_function(X_te); p = np.where(s > 0, 1, -1)
        res = dict(acc=(p == y_te).mean(), tp=int((p[y_te > 0] > 0).sum()), fp=int((p[y_te < 0] > 0).sum()))
        print(f'{name}: accuracy {res["acc"]:.4f} | detection rate {res["tp"]}/{N_TEST_POS} '
              f'= {res["tp"] / N_TEST_POS:.4f} | false positives {res["fp"]}/{N_TEST_NEG} = {res["fp"] / N_TEST_NEG:.5f}')
        return s, res

    svm1 = train_svm(X_tr, y_tr)
    s1, RES1 = evaluate(svm1, 'round 1 (random negatives)')
    """),
    code(r"""
    def show_examples(scores, n=7):
        pred = scores > 0
        rows = [('correct: person', np.where(pred & (y_te > 0))[0]), ('correct: background', np.where(~pred & (y_te < 0))[0]),
                ('missed person', np.where(~pred & (y_te > 0))[0]), ('false alarm', np.where(pred & (y_te < 0))[0])]
        fig, ax = plt.subplots(4, n, figsize=(1.35 * n, 4 * 2.5))
        for r, (title, idx) in enumerate(rows):
            pick = rng.choice(idx, min(n, len(idx)), replace=False) if len(idx) else []
            for c in range(n):
                a = ax[r, c]; a.axis('off')
                if c < len(pick):
                    a.imshow(P_te[pick[c]]); a.set_title(f'{scores[pick[c]]:+.2f}', fontsize=9)
            ax[r, 0].text(-0.1, 0.5, f'{title}\n({len(idx)})', transform=ax[r, 0].transAxes,
                          ha='right', va='center', fontsize=9)
        fig.suptitle('test windows and their SVM scores f(x)')
        fig.subplots_adjust(left=0.14, right=0.99, top=0.93, bottom=0.01, wspace=0.08, hspace=0.25)

    show_examples(s1)
    """),

    md(r"""
    **What did the SVM learn?** In the spirit of Fig. 6 of [Dalal & Triggs, 2005]: (a) average gradient magnitude
    of the training positives; (b) for each cell and orientation, the largest **positive** SVM weight among the blocks
    that contain the cell; (c) the same for the **negative** weights; (d) a test window, (e) its descriptor,
    (f) and (g) the descriptor multiplied by the positive and the negative weights. The positive weights concentrate
    on the head, shoulders and legs contour.
    """),
    code(r"""
    def per_cell(v):
        # map a D-vector (block layout) to cells: max over the blocks that contain each cell, negatives -> 0
        V = np.clip(v, 0, None).reshape(NBY, NBX, BLOCK, BLOCK, BINS)
        C = np.zeros((WIN_H // CELL, WIN_W // CELL, BINS))
        for u in range(NBY):
            for t in range(NBX):
                for dy in range(BLOCK):
                    for dx in range(BLOCK):
                        cy, cx = u * BSTRIDE + dy, t * BSTRIDE + dx
                        C[cy, cx] = np.maximum(C[cy, cx], V[u, t, dy, dx])
        return C

    def weight_figure(model):
        w = model.coef_.ravel()
        k = int(np.argmax(model.decision_function(X_te[:N_TEST_POS])))      # most confident test person
        x = X_te[k]
        black = np.zeros((WIN_H, WIN_W))
        panels = [('(a) mean |grad I|', None), ('(b) max positive w', per_cell(w)), ('(c) max negative w', per_cell(-w)),
                  ('(d) test window', None), ('(e) descriptor x', per_cell(x)),
                  ('(f) x * positive w', per_cell(x * w)), ('(g) x * negative w', per_cell(-x * w))]
        fig, ax = plt.subplots(1, 7, figsize=(14, 3.9))
        for a, (t, C) in zip(ax, panels):
            if t.startswith('(a)'):
                a.imshow(mag_sum, cmap='gray')
            elif t.startswith('(d)'):
                a.imshow(Pp_te[k])
            else:
                a.imshow(black, cmap='gray'); draw_glyph(a, C, lw=1.0)
            a.set_title(t, fontsize=9); a.axis('off')
        fig.tight_layout()

    weight_figure(svm1)
    """),

    md(r"""
    **One round of hard-negative mining.** Random windows are mostly easy. As in the paper, we scan training
    person-free photos exhaustively with the round-1 detector, collect the windows it wrongly accepts ($f(x) > 0$)
    and retrain with them. To stay within a few minutes we use a coarser pyramid (step 1.2) and keep at most the
    20 highest-scoring false positives per photo.

    Scanning every window is cheap because the score is linear: with $w_{u,v}$ the part of $w$ that multiplies block
    $(u,v)$ of the window and $B[i,j]$ the normalized block at grid position $(i,j)$ of the image,

    $$f(\text{window at } (y,x)) = b + \sum_{u=0}^{n_y-1} \sum_{v=0}^{n_x-1} w_{u,v}^\top\, B[y+u,\ x+v],$$

    i.e. $n_y n_x = 105$ small matrix products give the score of every window of a pyramid level at once
    (checked numerically in Section 4).
    """),
    code(r"""
    HARD_NEG_IMAGES = 975            # training photos to scan (lower it to run faster)
    HARD_STEP, HARD_PER_IMG = 1.2, 20

    def score_grid(B, w, b):
        # SVM score of every window of a block grid -> array (n_windows_y, n_windows_x)
        Wr = w.reshape(NBY, NBX, -1)
        ny, nx = B.shape[0] - NBY + 1, B.shape[1] - NBX + 1
        S = np.full((ny, nx), float(b))
        for u in range(NBY):
            for v in range(NBX):
                S += B[u:u + ny, v:v + nx] @ Wr[u, v]
        return S

    def pyramid(im, step, upscale=1.0):
        # yields (s, level) with s = original pixels per level pixel; stops when the window no longer fits
        s = 1.0 / upscale
        while True:
            h, w = round(im.shape[0] / s), round(im.shape[1] / s)
            if h < WIN_H or w < WIN_W:
                return
            yield s, cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)
            s *= step

    t0 = time.time()
    w1, b1 = svm1.coef_.ravel(), svm1.intercept_[0]
    mine = [neg_tr[i] for i in rng.choice(len(neg_tr), min(HARD_NEG_IMAGES, len(neg_tr)), replace=False)]
    hard, n_windows, n_found = [], 0, 0
    for p in mine:
        cand = []
        for s, lv in pyramid(read_rgb(p), HARD_STEP):
            B = hog_grid(lv); S = score_grid(B, w1, b1); n_windows += S.size
            cand += [(S[y, x], window_descriptor(B, y, x).astype(np.float32)) for y, x in zip(*np.nonzero(S > 0))]
        n_found += len(cand)
        hard += [d for _, d in sorted(cand, key=lambda c: -c[0])[:HARD_PER_IMG]]
    N_HARD = len(hard)
    print(f'scanned {len(mine)} photos, {n_windows} windows: {n_found} false positives, kept {N_HARD} '
          f'({time.time() - t0:.1f} s)')

    svm2 = train_svm(np.vstack([X_tr, np.array(hard)]), np.r_[y_tr, -np.ones(N_HARD)])
    _, RES1 = evaluate(svm1, 'round 1 (random negatives)')
    s2, RES2 = evaluate(svm2, 'round 2 (+ hard negatives)')
    """),

    md(r"""
    Random test windows are easy, so they say little about hard negatives. The paper instead scans **every**
    window of the person-free test photos and plots a DET curve: miss rate (fraction of test persons with
    $f(x) <$ threshold) against false positives per window (FPPW), while the threshold is swept
    [Dalal & Triggs, 2005]. We do the same on our held-out photos (pyramid step 1.2) for both models,
    and read off the threshold that gives $10^{-4}$ FPPW, the reference point used in the paper. Hard negatives
    move the bias $b$, so the threshold 0 of the retrained SVM is very strict; with `THRESHOLD = None` the detector
    of Section 4 uses this $10^{-4}$-FPPW threshold instead (it is set from person-free photos only).
    """),
    code(r"""
    t0 = time.time()
    w2, b2 = svm2.coef_.ravel(), svm2.intercept_[0]
    neg_scores = {1: [], 2: []}
    for p in neg_te:
        for s, lv in pyramid(read_rgb(p), HARD_STEP):
            B = hog_grid(lv)
            neg_scores[1].append(score_grid(B, w1, b1).ravel()); neg_scores[2].append(score_grid(B, w2, b2).ravel())
    neg_scores = {k: np.concatenate(v) for k, v in neg_scores.items()}
    pos_scores = {1: svm1.decision_function(X_te[:N_TEST_POS]), 2: svm2.decision_function(X_te[:N_TEST_POS])}
    N_SCAN_TE = neg_scores[1].size
    FP_SCAN = {k: int((neg_scores[k] > 0).sum()) for k in (1, 2)}
    print(f'scanned {len(neg_te)} test photos: {N_SCAN_TE} windows ({time.time() - t0:.1f} s)')
    for k in (1, 2):
        print(f'round {k}: windows with f > 0: {FP_SCAN[k]} (FPPW {FP_SCAN[k] / N_SCAN_TE:.1e}), '
              f'missed test persons: {int((pos_scores[k] <= 0).sum())}/{N_TEST_POS}')

    def det_curve(sp, sn):
        t = np.sort(sp)                                       # thresholds placed at the positive scores
        miss = np.arange(len(t)) / len(t)                     # positives below threshold t[i]
        fppw = (len(sn) - np.searchsorted(np.sort(sn), t)) / len(sn)   # negatives at or above t[i]
        return fppw, miss

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for k, lab in [(1, 'round 1: random negatives'), (2, 'round 2: + hard negatives')]:
        fppw, miss = det_curve(pos_scores[k], neg_scores[k]); ok = (fppw > 0) & (miss > 0)
        ax.loglog(fppw[ok], miss[ok], drawstyle='steps-post', label=lab)
    ax.set_xlabel('false positives per window (FPPW)'); ax.set_ylabel('miss rate'); ax.grid(True, which='both', alpha=.3)
    ax.set_title('DET curve: held-out persons vs. all windows of held-out photos', fontsize=10)

    # operating point used in the paper's comparisons: FPPW = 1e-4
    FPPW_TARGET = 1e-4
    THR_AT, MISS_AT = {}, {}
    for k in (1, 2):
        THR_AT[k] = np.quantile(neg_scores[k], 1 - FPPW_TARGET)     # score exceeded by 1e-4 of the negative windows
        MISS_AT[k] = (pos_scores[k] <= THR_AT[k]).mean()
        print(f'round {k}: at FPPW = {FPPW_TARGET:.0e} the threshold is {THR_AT[k]:+.3f} and the miss rate {MISS_AT[k]:.3f}')
    ax.axvline(FPPW_TARGET, color='gray', ls=':', lw=1); ax.legend();

    show_examples(s2)
    weight_figure(svm2)
    svm, W_FINAL, B_FINAL = svm2, svm2.coef_.ravel(), svm2.intercept_[0]
    """),

    # ------------------------------------------------------------------ 4. detection
    md(r"""
    ## 4. Detection with our HOG + our SVM
    1. **Image pyramid**: the photo is resized by $1/s$ for $s = 1, \lambda, \lambda^2, \dots$ ($\lambda$ = `SCALE_STEP`),
       until it is smaller than the window; a person of height $128\,s$ pixels fits the window at level $s$.
    2. **Sliding window**: at every level, one block grid; every window position (stride 8 px) gets the score
       $f = w^\top x + b$ via the formula of Section 3. Windows with $f >$ `THRESHOLD` (default: the $10^{-4}$-FPPW value of Section 3) are kept and mapped back
       to the original image ($\times s$).
    3. **Non-maximum suppression (NMS)**: several overlapping windows fire on one person. Greedy NMS keeps the
       highest-scoring box and removes every box whose intersection over union with it,
       $\mathrm{IoU}(A,B) = |A \cap B| / |A \cup B|$, exceeds `NMS_IOU`; then repeats.
       (The paper fuses detections with mean shift instead; greedy NMS is the simpler common substitute.)

    First a check that the score map equals the explicit dot product $w^\top x + b$ on sliced descriptors.
    """),
    code(r"""
    B0 = hog_grid(img); S0 = score_grid(B0, W_FINAL, B_FINAL)
    chk = [(y, x) for y, x in zip(rng.integers(0, S0.shape[0], 20), rng.integers(0, S0.shape[1], 20))]
    SCORE_DIFF = max(abs(W_FINAL @ window_descriptor(B0, y, x) + B_FINAL - S0[y, x]) for y, x in chk)
    print(f'block grid {B0.shape[:2]} -> {S0.size} windows at level 1; '
          f'max |score map - w.x - b| over 20 random windows = {SCORE_DIFF:.1e}')

    DET_THR = THR_AT[2] if THRESHOLD is None else THRESHOLD
    print(f'detection threshold: {DET_THR:+.3f}' + (' (1e-4 FPPW on held-out photos)' if THRESHOLD is None else ''))

    def detect(im, w, b, threshold=DET_THR, step=SCALE_STEP, upscale=UPSCALE):
        dets, n = [], 0
        for s, lv in pyramid(im, step, upscale):
            S = score_grid(hog_grid(lv), w, b); n += S.size
            dets += [(x * STEP * s, y * STEP * s, WIN_W * s, WIN_H * s, S[y, x]) for y, x in zip(*np.nonzero(S > threshold))]
        return np.array(dets, dtype=float).reshape(-1, 5), n

    def nms(D, iou=NMS_IOU):
        order = np.argsort(-D[:, 4]); keep = []
        x1, y1, x2, y2 = D[:, 0], D[:, 1], D[:, 0] + D[:, 2], D[:, 1] + D[:, 3]
        area = D[:, 2] * D[:, 3]
        while order.size:
            i, rest = order[0], order[1:]; keep.append(i)
            inter = (np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None) *
                     np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None))
            order = rest[inter / (area[i] + area[rest] - inter) <= iou]
        return D[keep]

    t0 = time.time()
    DETS, N_WIN = detect(img, W_FINAL, B_FINAL)
    OURS = nms(DETS)
    T_OURS = time.time() - t0
    print(f'{N_WIN} windows scanned, {len(DETS)} above threshold {DET_THR:+.3f}, {len(OURS)} after NMS ({T_OURS:.1f} s)')
    print('scores after NMS:', np.round(OURS[:, 4], 2))

    def draw_boxes(ax, D, color, label=True, lw=2):
        for x, y, w, h, s in D:
            ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=color, lw=lw))
            if label:
                ax.text(x, y - 3, f'{s:.2f}', color=color, fontsize=8, va='bottom')

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    ax[0].imshow(img); draw_boxes(ax[0], DETS, 'yellow', label=False, lw=0.8)
    ax[0].set_title(f'all windows with f > {DET_THR:+.3f}: {len(DETS)}')
    ax[1].imshow(img); draw_boxes(ax[1], OURS, 'lime')
    ax[1].set_title(f'after NMS (IoU > {NMS_IOU} removed): {len(OURS)}')
    for a in ax: a.axis('off')
    fig.tight_layout()
    """),

    # ------------------------------------------------------------------ 5. OpenCV
    md(r"""
    ## 5. The same with OpenCV
    `cv2.HOGDescriptor()` uses the default parameters of the paper, and `HOGDescriptor_getDefaultPeopleDetector()`
    returns a linear SVM already trained on INRIA Person (OpenCV documentation). `detectMultiScale` builds the
    pyramid (`scale=1.05`), slides the window (`winStride=(8, 8)`, `padding=(16, 16)` extra border) and already
    groups overlapping hits (`groupRectangles`); `cv2.dnn.NMSBoxes` then applies the same greedy IoU rule as our `nms`.
    """),
    code(r"""
    cv_hog = cv2.HOGDescriptor()
    cv_hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    print(f'OpenCV {cv2.__version__}: window {cv_hog.winSize}, cell {cv_hog.cellSize}, block {cv_hog.blockSize}, '
          f'block stride {cv_hog.blockStride}, bins {cv_hog.nbins}, descriptor size {cv_hog.getDescriptorSize()}')
    print(f'gammaCorrection={cv_hog.gammaCorrection}, winSigma={cv_hog.getWinSigma()}, L2HysThreshold={cv_hog.L2HysThreshold}')

    t0 = time.time()
    big = cv2.resize(img, None, fx=UPSCALE, fy=UPSCALE) if UPSCALE != 1 else img
    rects, weights = cv_hog.detectMultiScale(cv2.cvtColor(big, cv2.COLOR_RGB2BGR), winStride=(8, 8), padding=(16, 16), scale=1.05)
    CVD = np.c_[np.reshape(rects, (-1, 4)) / UPSCALE, np.ravel(weights)].astype(float)
    keep = cv2.dnn.NMSBoxes(CVD[:, :4].round().astype(int).tolist(), CVD[:, 4].tolist(), 0.0, NMS_IOU) if len(CVD) else []
    OPENCV = CVD[np.ravel(keep).astype(int)] if len(keep) else CVD[:0]
    T_CV = time.time() - t0
    print(f'detectMultiScale: {len(CVD)} grouped detections, {len(OPENCV)} after NMS ({T_CV:.2f} s)')
    print('OpenCV scores after NMS:', np.round(OPENCV[:, 4], 2))

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    ax[0].imshow(img); draw_boxes(ax[0], OURS, 'lime'); ax[0].set_title(f'our HOG + our SVM: {len(OURS)} detections')
    ax[1].imshow(img); draw_boxes(ax[1], OPENCV, 'orange'); ax[1].set_title(f'OpenCV HOG + default people SVM: {len(OPENCV)} detections')
    for a in ax: a.axis('off')
    fig.tight_layout()
    """),

    md(r"""
    **Descriptor comparison on one window.** `hog.compute()` on the same 64×128 window gives a vector of the same
    length but not the same values. OpenCV (i) stores the blocks column by column and the cells inside a block
    column by column, (ii) applies square-root gamma compression to the input (`gammaCorrection`), (iii) weights the
    pixels of each block with a Gaussian ($\sigma$ = `winSigma`), and (iv) interpolates votes trilinearly, i.e. also
    between neighbouring cells, not only between bins; it also pads the image border instead of setting the border
    gradient to zero. We reorder our vector to OpenCV's layout and also try the square-root gamma to see how much
    each step closes the gap.
    """),
    code(r"""
    if (CELL, BINS, BLOCK, BSTRIDE, WIN_W, WIN_H) == (8, 9, 2, 1, 64, 128):
        x_cv = cv_hog.compute(cv2.cvtColor(win, cv2.COLOR_RGB2BGR)).ravel()
        to_cv = lambda x: x.reshape(NBY, NBX, BLOCK, BLOCK, BINS).transpose(1, 0, 3, 2, 4).ravel()
        x_gamma = window_descriptor(hog_grid(np.sqrt(win.astype(np.float64))), 0, 0)
        CV_CMP = {}
        for name, x in [('ours, our block order', x_win), ('ours, reordered to OpenCV layout', to_cv(x_win)),
                        ('ours + sqrt gamma, reordered', to_cv(x_gamma))]:
            CV_CMP[name] = (np.corrcoef(x, x_cv)[0, 1], np.abs(x - x_cv).max())
            print(f'{name:36s}: correlation with hog.compute() = {CV_CMP[name][0]:.4f}, max |diff| = {CV_CMP[name][1]:.3f}')
        k = np.arange(4 * BINS)                       # first two blocks in OpenCV order
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.bar(k - .2, to_cv(x_gamma)[:k.size], .4, label='ours (+ sqrt gamma), OpenCV order')
        ax.bar(k + .2, x_cv[:k.size], .4, label='OpenCV hog.compute()')
        ax.set_xlabel('descriptor index'); ax.set_title('first two blocks of the descriptor'); ax.legend()
    else:
        CV_CMP = {}
        print('comparison skipped: OpenCV is used with the default parameters only')
    """),

    # ------------------------------------------------------------------ 6. summary
    md(r"""
    ## 6. Summary
    - The NumPy HOG follows the paper step by step: $[-1,0,1]$ gradients, unsigned 9-bin histograms with linear
      vote interpolation in 8×8 cells, L2-Hys over overlapping 2×2-cell blocks, 3780 values per 64×128 window.
      With hard binning it reproduces scikit-image's `hog`.
    - Computing the block grid once per pyramid level and slicing it per window makes training and
      sliding-window detection fast enough for a laptop; the linear SVM score of every window is a sum of
      105 small matrix products.
    - A linear SVM trained on about eleven thousand INRIA windows (counts printed below) separates held-out
      person crops from random background windows with high accuracy. Random windows are easy, though: scanning
      all windows of held-out person-free photos is the harder test used in the paper.
    - One round of hard-negative mining lowers the miss rate in the low-FPPW regime of the paper ($10^{-4}$), but it
      also shifts the scores, so the detection threshold has to be chosen again (here: at $10^{-4}$ FPPW).
    - On the default photo (`001119.jpg`) both detectors find the people standing in the upper part of the photo;
      both miss the woman walking in the centre, who is seen from above, unlike the eye-level INRIA photos.
      Our detector, trained on a fraction of INRIA in seconds, also returns one large false box, while OpenCV's
      pre-trained detector returns none.

    The measured numbers of this run:
    """),
    code(r"""
    print(f'image: {IMAGE.name}, cell {CELL}, bins {BINS}, block {BLOCK}x{BLOCK} stride {BSTRIDE}, window {WIN_W}x{WIN_H}')
    print(f'descriptor length: {x_win.size} (expected {D_EXPECTED})')
    print(f'vs scikit-image: max diff {SK_DIFF_HARD:.2e} (hard binning), {SK_DIFF_INTERP:.3f} (interpolation)')
    for k, (c, d) in CV_CMP.items():
        print(f'vs OpenCV compute(), {k}: correlation {c:.4f}')
    print(f'training: {N_TRAIN_POS} positives + {N_TRAIN_NEG} random negatives + {N_HARD} hard negatives')
    print(f'test: {N_TEST_POS} positives + {N_TEST_NEG} negatives')
    for name, r in [('round 1', RES1), ('round 2', RES2)]:
        k = int(name[-1])
        print(f'  {name}: accuracy {r["acc"]:.4f}, detection rate {r["tp"] / N_TEST_POS:.4f}, '
              f'false positives {r["fp"]}/{N_TEST_NEG} random windows, {FP_SCAN[k]}/{N_SCAN_TE} scanned windows; '
              f'miss rate at 1e-4 FPPW {MISS_AT[k]:.3f}')
    print(f'detection threshold {DET_THR:+.3f}, upscale {UPSCALE}, pyramid step {SCALE_STEP}, NMS IoU {NMS_IOU}')
    print(f'detections on {IMAGE.name}: ours {len(OURS)} (from {len(DETS)} windows above threshold), OpenCV {len(OPENCV)}')
    print(f'total notebook runtime: {time.time() - T_START:.0f} s')
    """),
]

nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (cv_hog)", "language": "python"}
(ROOT / "demo").mkdir(exist_ok=True)
nbf.write(nb, ROOT / "demo" / "HOG_svm_demo.ipynb")
print("wrote demo/HOG_svm_demo.ipynb")
