# Histograms of Oriented Gradients (HOG) for Pedestrian Detection

**English** · [Tiếng Việt](#tiếng-việt)

Course presentation for **Computer Vision (EE5363)**, Ho Chi Minh City University of Technology (HCMUT – VNU-HCM).
Presenter: **Nguyễn Gia Khiêm** · Lecturer: **Phạm Việt Cường**

The talk explains the HOG descriptor of Dalal & Triggs (CVPR 2005) and its use with a linear SVM for pedestrian
detection. It starts from the problem of pedestrian detection before deep learning and Haar features
(Viola–Jones). Then it builds the HOG chain step by step: gradients, orientation voting in cells, block
normalization, and the 3780-D descriptor of a 64×128 window. It ends with sliding-window detection and a discussion.

## Contents

| Path | What it is |
|---|---|
| `html/deck/` | Interactive web version of the slides. Open `html/deck/index.html` in a browser; it works offline from the file system. |
| `html/src/` | Sources of the web deck (HTML, CSS, JavaScript). |
| `py-notebook/HOG_implementation.ipynb` | HOG from scratch in NumPy, applied to pedestrian detection. |
| `scripts/` | Python scripts that generate the figures, the notebooks and the web deck. |
| `figures/` | Generated figures (`figures/`, `figures/v2/`), equation images (`figures/eq/`) and figures cropped from the papers (`figures/paper/`). |
| `Dataset/` | Two campus photos used in the figures and in the demo. |
| `Dalal-cvpr05.pdf`, `0734_viola.pdf` | The two primary papers (see References). |

The PowerPoint master file and the INRIA Person dataset are not in this repository.

## Web deck

Open `html/deck/index.html`. The slides are rendered from the PowerPoint file. Several slides are live:

- **2.1:** intensity profile along a row.
- **3.2–3.4:** Gx and Gy, magnitude and orientation, and orientation voting in a cell. You pick a cell or a pixel.
- **3.5:** block normalization under a change of contrast.
- **3.6:** the 3780-D vector.
- **Last slide:** a demo with a HOG explorer (adjustable cell size and number of bins) and a pedestrian detector. The detector is OpenCV's `HOGDescriptor` with its default INRIA people SVM, re-implemented in JavaScript.

Keys:

| Key | Action |
|---|---|
| ← → | Previous / next slide |
| `O` | Overview of all slides |
| `F` | Full screen |
| `Home` / `End` | First / last slide |

## Running the scripts

Requires Python 3 with numpy, opencv-python (**< 5**, since OpenCV 5 dropped `cv2.HOGDescriptor`), scikit-image,
matplotlib, pillow, python-pptx, lxml, pymupdf, nbformat and scikit-learn.

```
python scripts/make_figures.py       # figures/
python scripts/make_figures_v2.py    # figures/v2/
python scripts/crop_paper_figures.py # figures/paper/
python scripts/build_html.py         # html/deck/ (needs Windows, PowerPoint and HOG_presentation.pptx)
```

INRIA Person can be downloaded from the Hugging Face mirror `marcelarosalesj/inria-person` into `Dataset/inria-person/`.

## References

- N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," CVPR 2005.
- P. Viola, M. Jones and D. Snow, "Detecting Pedestrians Using Patterns of Motion and Appearance," ICCV 2003.
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," IJCV 2004.
- OpenCV and scikit-image documentation.

The two papers and the figures cropped from them are included for study in the course. Their copyright belongs to
their authors and publishers.

## Acknowledgements

I sincerely thank **Mr. Phạm Việt Cường**, lecturer of the Computer Vision course at HCMUT, for his teaching
throughout the semester and for his guidance on this presentation.

---

<a id="tiếng-việt"></a>

# Histograms of Oriented Gradients (HOG) cho bài toán Pedestrian Detection

[English](#histograms-of-oriented-gradients-hog-for-pedestrian-detection) · **Tiếng Việt**

Bài thuyết trình môn **Computer Vision (EE5363)**, Trường Đại học Bách Khoa – ĐHQG TP.HCM (HCMUT).
Người trình bày: **Nguyễn Gia Khiêm** · Giảng viên: **Phạm Việt Cường**

Bài thuyết trình giải thích HOG descriptor của Dalal & Triggs (CVPR 2005) và cách dùng nó cùng linear SVM cho
pedestrian detection. Bài bắt đầu từ bài toán pedestrian detection trước thời deep learning và Haar features
(Viola–Jones). Sau đó bài dựng từng bước của HOG: gradient, orientation voting trong cell, block normalization, và
descriptor 3780 chiều của một window 64×128. Cuối cùng là sliding-window detection và phần thảo luận.

## Nội dung

| Đường dẫn | Mô tả |
|---|---|
| `html/deck/` | Bản web tương tác của slide. Mở `html/deck/index.html` bằng trình duyệt; chạy offline trực tiếp từ file. |
| `html/src/` | Mã nguồn của bản web (HTML, CSS, JavaScript). |
| `py-notebook/HOG_implementation.ipynb` | Cài đặt HOG from scratch bằng NumPy, áp dụng cho pedestrian detection. |
| `scripts/` | Các script Python tạo hình, notebook và bản web. |
| `figures/` | Hình tạo ra (`figures/`, `figures/v2/`), ảnh công thức (`figures/eq/`) và hình cắt từ paper (`figures/paper/`). |
| `Dataset/` | Hai ảnh chụp campus dùng cho hình minh hoạ và demo. |
| `Dalal-cvpr05.pdf`, `0734_viola.pdf` | Hai paper chính (xem References). |

File PowerPoint gốc và INRIA Person dataset không có trong repo này.

## Bản web

Mở `html/deck/index.html`. Các slide được render từ file PowerPoint. Một số slide có tương tác:

- **2.1:** intensity profile theo một hàng.
- **3.2–3.4:** Gx và Gy, magnitude và orientation, và orientation voting trong một cell. Bạn chọn một cell hoặc một pixel.
- **3.5:** block normalization khi thay đổi contrast.
- **3.6:** vector 3780 chiều.
- **Slide cuối:** demo gồm HOG explorer (chỉnh cell size và số bin) và pedestrian detector. Detector là `HOGDescriptor` của OpenCV với INRIA people SVM mặc định, được viết lại bằng JavaScript.

Phím tắt:

| Phím | Chức năng |
|---|---|
| ← → | Slide trước / sau |
| `O` | Xem tổng quan các slide |
| `F` | Toàn màn hình |
| `Home` / `End` | Slide đầu / cuối |

## Chạy script

Cần Python 3 với numpy, opencv-python (**< 5**, vì OpenCV 5 đã bỏ `cv2.HOGDescriptor`), scikit-image, matplotlib,
pillow, python-pptx, lxml, pymupdf, nbformat và scikit-learn.

```
python scripts/make_figures.py       # figures/
python scripts/make_figures_v2.py    # figures/v2/
python scripts/crop_paper_figures.py # figures/paper/
python scripts/build_html.py         # html/deck/ (cần Windows, PowerPoint và HOG_presentation.pptx)
```

INRIA Person có thể tải từ bản mirror trên Hugging Face `marcelarosalesj/inria-person`, đặt vào `Dataset/inria-person/`.

## Tài liệu tham khảo

Xem phần [References](#references) ở trên. Hai paper và các hình cắt từ paper được đưa vào để phục vụ việc học
trong môn; bản quyền thuộc về tác giả và nhà xuất bản.

## Lời cảm ơn

Em xin chân thành cảm ơn **thầy Phạm Việt Cường**, giảng viên môn Computer Vision tại Trường Đại học Bách Khoa –
ĐHQG TP.HCM, đã tận tình giảng dạy trong suốt học kỳ và hướng dẫn em thực hiện bài thuyết trình này.
