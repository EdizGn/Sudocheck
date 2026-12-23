# CENG471 Dönem Projesi

## 1. Başlık

Robust Camera-Based Sudoku Recognition, Answer Verification and Augmented Reality Solving Under Real-World Conditions

## 2. Açıklama

In this project, we will develop a system that detects, reads and solves Sudoku puzzles from photos and live webcam video using image processing techniques. Images will be preprocessed with illumination correction and adaptive thresholding, and the grid will be detected with contour-based and Hough line-based methods, which will be compared. Perspective correction and dewarping will be applied for tilted and curved pages. Digits will be recognized with template matching, HOG+SVM and a small CNN, and the methods will be compared. The system will also separate printed digits from handwritten ones, so it can check the user's handwritten answers. The solution will be projected back onto the paper in real time. The system will be evaluated on a public Sudoku image dataset and our own photos under different lighting, angle and blur conditions, using grid detection rate, cell accuracy, full-grid accuracy and FPS.

## 3. Görev dağılımı

**Ediz:** image preprocessing and grid extraction, including illumination correction, adaptive thresholding, morphological cleaning, grid detection with contour and Hough methods, perspective correction, dewarping for curved pages, cell extraction and the robustness tests under lighting, angle and blur changes.

**Kerim Emre:** digit recognition and application development, including implementing and comparing template matching, HOG+SVM and CNN classifiers, printed/handwritten digit classification and answer verification, the backtracking solver, the real-time augmented reality overlay and the user interface.

**Ortak:** dataset collection and labeling, literature review, the final report and the presentation.

## 4. Kaynaklar

- Wicht, B., & Hennebert, J. (2014). Camera-based Sudoku recognition with deep belief network. IEEE SoCPaR, 83–88.
- Wicht, B., & Hennebert, J. (2015). Mixed handwritten and printed digit recognition in Sudoku with Convolutional Deep Belief Network. ICDAR, 861–865.
- Gonzalez, R. C., & Woods, R. E. (2018). Digital Image Processing (4th ed.). Pearson.
- Sauvola, J., & Pietikäinen, M. (2000). Adaptive document image binarization. Pattern Recognition, 33(2), 225–236.
- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. IEEE CVPR, 886–893.
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11), 2278–2324.
- Sudoku Dataset: https://github.com/wichtounet/sudoku_dataset

---

## Ek: Ediz'in görevleri ve ders materyali

Ediz'in her görevinin bu klasörde hangi materyale dayandığı:

| Görev | İlgili materyal | Not |
|---|---|---|
| Illumination correction | `hafta11` (opening, `o9_real_grayscale.m`), `hafta07` histogram, `hafta05_06` gamma/log | Arka planı büyük bir `strel` ile `imopen` yaparak kestirip görüntüden çıkarmak (top-hat) derste var olan opening'in doğrudan uygulaması |
| Adaptive thresholding | `hafta04`, `hafta05_06` (global eşikleme), `hafta08_09/o6_Smoothing_and_Object_Thresholding.m` | Derste sadece global eşikleme var. Sauvola (kaynaklarda) ve `adaptthresh` / `cv2.adaptiveThreshold` projede ayrıca eklenecek |
| Morphological cleaning | `hafta11` (erosion/dilation, opening/closing, hole filling, `o7_real_text_open_close.m`) | Derste en iyi karşılığı olan kısım |
| Grid detection: contour | `hafta11/o3_boundary_extraction.m`, `hafta10` edge detection | En büyük dörtgen kontur = ızgara |
| Grid detection: Hough | `hafta10/o8_EXTENSION_Prewitt_LoG_Canny.m` (Canny) | Hough derste yok. Canny çıktısına `hough`/`cv2.HoughLines` uygulanacak |
| Perspective correction | `hafta04` geometric transformations (affine, interpolation) | Derste affine var. Sudoku için 4 köşeden projektif dönüşüm (homography) gerekiyor |
| Dewarping (curved pages) | — | Derste yok, literatürden gelecek |
| Cell extraction | `hafta11/o4_hole_filling.m` (`imfill`) | 9×9 bölme + kenar çizgilerini temizleme |
| Robustness tests (blur, ışık) | `hafta08_09` (blur, Gaussian, median), `hafta05_06` (gamma) | Test görüntülerini bozmak için de kullanılabilir |

`iris_siniflandirma/` içindeki kNN / Decision Tree / Naive Bayes notebook'ları Kerim Emre'nin sınıflandırma tarafına (HOG+SVM karşılaştırması) örnek olabilir.
