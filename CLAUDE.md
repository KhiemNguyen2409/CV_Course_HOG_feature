# HOG Presentation — Computer Vision Course (HCMUT)

Group presentation on **Histograms of Oriented Gradients (HOG)**.

## Talk
- Length: **10–15 min**, about **12–18 slides**.
- Audience: classmates and the lecturer. They know CV basics such as gradients, convolution and filters, but not HOG.
- Group talk. Don't plan who presents which section; focus on a strong storyline that flows from motivation to method to results.

## Language
- Slides in **English**.
- **No speaker notes.**
- **Chatting with the user:** the user writes in English or Vietnamese. Reply in the language they used.
  - When replying in Vietnamese, keep all technical and academic terms in English, e.g. "tính gradient magnitude cho mỗi cell, sau đó block normalization bằng L2-Hys".

## Format
- **PowerPoint (`HOG_presentation.pptx`) is the master copy.** The user edits it by hand (drag and drop).
  - Never overwrite the user's edits. Read the current PPTX before changing it.
  - **Before rebuilding, archive the current PPTX** (and the build scripts) in `archive/<version>_<date>/`.
- **Order of work (v2, agreed 2026-12-05):** build the PPTX with static figures first → the user adjusts the design → only after the user confirms, rebuild the HTML deck with the interactive slides. The user confirmed the final PPTX on 2026-12-06 and the HTML v3 was built from it; keep the PPTX untouched when rebuilding the HTML.
- **Titles of sections and slides are short technical noun phrases**, never a sentence or a question (they read as AI-generated). E.g. "Why are pedestrians hard to detect?" → "Problem of pedestrian detection".
- **Web/HTML deck (v3, 2026-12-06)** in `html/deck/`: every PPTX slide before "References" (20 since slide 1.4 and the user's "Disclaimer" slide 2 were added; slides without a header group, like the title and the disclaimer, are static) + a demo slide on the References background, no appendix. Old HTML (v2) is in `archive/html_v2_2026-12-06/`.
  - Each slide background is rendered by PowerPoint itself (COM export), so it matches the PPTX exactly. On live slides the static figures are removed before rendering, and the browser draws widgets at the positions of those shapes, read from the PPTX (`LIVE` table in `scripts/build_html.py`: slide title prefix such as "3.5" → shape name + approximate top). Slides are found by their titles, not numbers, so adding or moving slides in PowerPoint needs no script change; widget rects are `DATA.rects['<live name>.<key>']`, e.g. `R['block.note']` in `live.js`.
  - Live slides (shared state: a cell or pixel picked on one slide carries over to the others):
    - 2.1: drag the orange row.
    - 3.2: pick a cell in the window and a pixel in the grids; border pixels show the neighbour ring.
    - 3.3: pick a pixel; the vector sum Gx + Gy = ∇I is drawn.
    - 3.4: pick a cell or pixel; Play/Step/Reset clip over all 64 votes with a speed slider; `P` toggles play.
    - 3.5: pick a block, or a cell to see the blocks that contain it. Contrast change of the "dark" copy: linear × k (slider; cancelled exactly by the L2-norm) or gamma γ (not cancelled). The note "(1)…(2)…" (TextBox 579) is live and follows the setting.
    - 3.6: pick a block on the window or click/drag in the 3780-D vector; the block and the next two (scan order, wrapping rows) are coloured, the brace tip and arrow follow. Block shared with 3.5.
  - HTML-only changes go in `HTML_EXTRA` in `scripts/build_html.py` (applied to the temporary copies before rendering). It is empty now: the user put the Dalal title block into slide 1.5 of the PPTX by hand, so the HTML-only copy was removed (2026-12-06).
  - GIF pictures on talk slides (e.g. the Disclaimer slide) are copied to `html/deck/media/` and laid over the render at their PPTX position, because `Slide.Export` keeps only the first frame.
  - The section tabs in the header of every slide jump to the first slide of that section (`DATA.nav`, computed from the PPTX header group and the "k.1" titles).
    - Demo: photo picker or upload, |∇I| and HOG glyph views (cell size and bin count sliders), and a pedestrian detector.
  - The demo detector is OpenCV's HOGDescriptor re-implemented in JS with the default INRIA people SVM. It was checked against Python: descriptor max diff 7e-5; same 6 detections on 001119.
  - Sources: `html/src/` (index.html, deck.css, deck.js, hog_core.js, live.js, demo.js).
  - Build: `python scripts/build_html.py`. Add `--no-render` to reuse the slide renders after JS/CSS-only changes.
  - Works offline from `file://`: data, photos and the STIX font are embedded in `data.js`, `demo_images.js` and `fonts.css`. Photos in `images/campus/` are added to the demo automatically.
  - Debug URL params: `?shot` (no fade), `?pick=cy,cx,r,c`, `?clip=k` (slide 3.4), `?gamma=γ` (slide 3.5), `?view=hog|both|grad` (demo).
  - When editing `html/src` files from PowerShell, read and write UTF-8 explicitly: `Get-Content` without `-Encoding` garbles ∇, −, °.
- Demos sit **outside the 15-minute limit**: the HTML demo slide plus the notebook `demo/HOG_demo.ipynb`.
- Real images come from the group's **own HCMUT campus photos** in `images/campus/`. Use a placeholder until they arrive.
- Dalal paper figures may be reused with the citation [Dalal & Triggs, 2005].
- **Outline v2 (approved 2026-12-05)**, about 18 timed slides + demo + appendix:
  1. Motivation: cover · object detection today and in 2005 · problem of pedestrian detection · features and classification (feature, extractor, feature vector → classifier; raw pixels, Haar, SIFT) · Viola–Jones recap (linked to the face detector learned in class; why it fails for pedestrians) · Dalal's idea + simple chain + the term H·O·G split into its words (linking to Part 2). No agenda slide.
  2. Background (only what the talk needs): image gradient (with one line: θ = direction of steepest change, normal to the edge = "Oriented") · histogram and weighted histogram.
  3. HOG descriptor (the focus): Dalal's chain with the HOG stages highlighted, no parameters · gradients Gx, Gy (σ choice, zoom on real numbers, arrows) · magnitude and orientation (Gx, Gy overlaid → per-pixel |∇I|, θ) · orientation voting in a cell of the real image (no "design choices") · block normalization, visualized · from blocks to the 3780-D HOG vector and the glyph · recap with the parameter table.
  4. Human detection: training diagram with an illustration under each block · detection (image pyramid, sliding window, NMS) on a real photo.
  5. Discussion: strengths and limitations of HOG (figures) · later work and where HOG is still used (figures) · references.
  - Demo (outside the time limit): detection results on real photos, HOG explorer, notebook.
  - **Appendix (printable handout for classmates):** gamma & colour normalization, directional derivative, orientation binning/interpolation, norms (L1, L1-sqrt, L2, L2-Hys), SVM & linear SVM, image pyramid & sliding window, NMS, the paper's parameter study, MIT vs INRIA datasets. Parameter comparisons from the paper go here, not in the main talk.
- Original design with the **HCMUT/BK logo** on the title slide only.
- Style: **academic, detailed, light background.**
  - Must NOT look AI-generated: no oversized hero diagrams, no giant decorative numbers or meaningless stat callouts, no emoji, no icon clutter.
  - Lecture-slide density: real text, equations and figures that carry information.
- Simple transitions only.

## Content
- Math: **key equations**, with every symbol explained:
  - gradient magnitude and orientation
  - orientation binning and votes
  - block normalization (L2-Hys)
  - descriptor length
- Scope:
  1. Motivation and comparison with **Haar features (Viola-Jones)**, using `0734_viola.pdf`
  2. The core HOG pipeline
  3. **HOG + linear SVM** pedestrian detection: sliding window and INRIA results, using `Dalal-cvpr05.pdf`
- Visuals: both of the following:
  - **Real generated figures** made with **Python (scikit-image / OpenCV)**: gradients, cell histograms and HOG glyphs on real images
  - **One interactive slide**: HOG computed live in the browser with JavaScript, with adjustable cell size and bin count

## Sources
- Primary: the two PDFs in this folder, Dalal & Triggs (CVPR 2005) and Viola & Jones.
- Trusted extras are allowed, such as OpenCV and scikit-image docs and well-known papers.
- Cite as [Author, Year] and include a references slide.
- **No unverified numbers.** Every statistic must trace to a cited source. Never invent figures.

## Environment
- Conda env **`cv_hog`** (Miniforge at `C:\ProgramData\miniforge3`; env at `%USERPROFILE%\.conda\envs\cv_hog`).
  - It is not on PATH. Prefix commands with:
    `$env:Path = "$env:USERPROFILE\.conda\envs\cv_hog;$env:USERPROFILE\.conda\envs\cv_hog\Scripts;$env:USERPROFILE\.conda\envs\cv_hog\Library\bin;" + $env:Path`
  - VS Code cannot activate `cv_hog` ("Failed to get activated conda env vars"), so a kernel started there lacks `Library\bin` on PATH and numpy's MKL crashes it (exit 0xC06D007F, at the first matrix product, e.g. `plt.imshow`). The workspace `.env` puts `Library\bin` on PATH for kernels; keep it.
  - OpenCV must stay **< 5**, because 5.x dropped `cv2.HOGDescriptor`. Install OpenCV with pip, not conda: the conda package's activation script breaks on the space in the user path.
- Slide previews are rendered with the **PowerPoint COM API** (`Slide.Export`). LibreOffice is not installed.
- Scripts in `scripts/`:
  - `make_figures.py` → `figures/`
  - `make_figures_v2.py` → `figures/v2/` (figures for outline v2; run after `make_figures.py`)
  - `crop_paper_figures.py` → `figures/paper/`
  - `build_notebook.py` → `demo/HOG_demo.ipynb`
  - `build_notebook_svm.py` → `demo/HOG_svm_demo.ipynb` (HOG from scratch in NumPy + linear SVM trained on INRIA + detection, then the same with OpenCV; about 2.5 min to execute; needs scikit-learn, installed with pip in `cv_hog`)
  - `make_figure_sift.py` → `figures/v2/sift_pedestrians.png` (SIFT keypoints on 4 INRIA windows vs the HOG grid), used by `add_slide_sift.py`, which inserted slide **1.4 SIFT keypoints for pedestrian detection** into the hand-edited PPTX on 2026-12-06 (archive in `archive/v3_2026-12-06/`). The user then edited it by hand (figure only, enlarged); the HTML deck was rebuilt from that version.
  - `build_pptx.py` → `HOG_presentation.pptx`. It is built from `Sample-Presentation.pptx` (the team's template) and refuses to overwrite without `--force`.
- Data:
  - `Dataset/001119.jpg`: campus photo
  - `Dataset/inria-person/`: INRIA Person, Hugging Face mirror `marcelarosalesj/inria-person`

## Workflow
1. **Outline first.** Propose the storyline slide by slide and wait for the user's approval.
2. Then draft the full deck for the user to review.
- Keep generated figures and scripts in the project folder; Python scripts go in a separate `scripts/` folder.
