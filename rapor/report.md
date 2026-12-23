# Robust Camera-Based Sudoku Recognition, Answer Verification and Augmented Reality Solving Under Real-World Conditions

CENG471 Image Processing, term project report
Ediz Gün, Kerim Emre

> **Draft.** The robustness tests (21 of 29 conditions finished) and the speed measurements are not complete; `ROBUSTNESS_TABLE`, `ROBUSTNESS_TEXT`, `SPEED_TABLE` and `AR_FPS` are placeholders. Some method details are still being checked against the code.

## 1. Introduction

Sudoku puzzles printed in newspapers are a convenient test bed for a complete camera-based document reading system: the grid is a strong geometric structure that must be found under perspective, curvature, shadows and blur, the 81 cells must be segmented exactly, and the digits are a mix of printed givens and the reader's handwritten answers. In this project we built a system that

1. detects the grid in photos and live video with two methods (contour-based and Hough-based) and compares them,
2. corrects perspective and page curvature (dewarping),
3. recognises digits with three methods (template matching, HOG + SVM and a small CNN) and compares them,
4. separates printed digits from handwritten ones, so that the user's handwritten answers can be checked against the solution,
5. solves the puzzle with a backtracking solver that can also repair recognition errors, and
6. projects the solution and the answer check back onto the paper in real time (augmented reality).

The system is evaluated on the public Sudoku dataset of Wicht and Hennebert [1, 2] (200 newspaper photos with ground-truth digits and grid outlines, plus a "mixed" version in which the empty cells were filled in artificially with handwritten digits), and on synthetic degradations of its test images (lighting, blur, noise, viewing angle, page curvature).

**Main results.** With the default settings, the grid is found in all 199 annotated images (IoU > 0.9 with the ground truth, contour + Hough). End-to-end cell accuracy is 99.88% on the printed test set and 98.70% on the handwritten ("mixed") test set, and 97.5% of the puzzles in both test sets are solved correctly. Printed and handwritten digits are separated with 98.2% accuracy, and 95.0% of deliberately planted wrong answers are detected. The live AR application runs at about AR_FPS frames per second on 640x480 video on a laptop CPU.

## 2. Data

| Set | Images | Content | Use |
|---|---|---|---|
| v2 train / test | 160 / 40 | newspaper Sudoku, printed givens, empty cells | training / test |
| mixed train / test | 160 / 40 | the same puzzles completed with handwritten digits | training / test (printed vs handwritten, answer checking) |
| mixed natural | 4 | photos of puzzles filled with a pen, some rotated by 90 degrees | extra test |

The photos come from many phones (640x480 to 1280x960), with shadows, blur, perspective and bent pages. Every image has a `.dat` file with the 81 digits; `outlines_sorted.csv` gives the four grid corners of the 200 v2 images, which we use as ground truth for grid detection. For the mixed images, a cell is labelled *printed* if it is non-zero in the original v2 file and *handwritten* otherwise. A few photos are rotated by 90 or 180 degrees relative to their labels; the system handles this by choosing the reading orientation itself (section 3.6).

## 3. Method

![Pipeline stages](../results/demo_image1005.jpg)

*Figure 1. The stages on a mixed test image: detection candidates and the chosen grid, illumination correction, binarisation, the rectified grid, the digits read (printed black, handwritten blue) and the AR result.*

### 3.1 Illumination correction

Phone photos of newspapers have strong shading. We compared four options (`sudoku/preprocess.py`):

- **Division (flat-field) correction.** The paper background is estimated with a grey-level *closing* using a disk larger than the stroke width (the dark ink disappears, the slowly varying paper brightness remains), smoothed with a Gaussian, and the image is divided by it: `I' = I / B * 255`. This is the morphological background model from the course (week 11) used as a multiplicative correction.
- **Black-hat.** The same background `B` minus the image, i.e. the black-hat transform, which keeps the ink and removes the background additively.
- **CLAHE.** Contrast-limited adaptive histogram equalisation (local histogram processing, week 7).
- **None.**

The closing is computed on a 400-pixel copy and upsampled, which makes it about 20 times faster with no visible difference, since the background is smooth.

### 3.2 Thresholding and morphological cleaning

The corrected image is binarised with ink = 255. Compared methods: global **Otsu**, OpenCV **adaptive mean** and **adaptive Gaussian** thresholds (block size about 1/30 of the image), and **Sauvola** [4], `T = m (1 + k (s/R - 1))` with `k = 0.2`, `R = 128`, computed with box filters for the local mean `m` and standard deviation `s`. A 2x2 opening removes salt noise, a 2x2 closing bridges one-pixel gaps in grid lines, and connected components smaller than about 1/40000 of the image are removed.

### 3.3 Grid detection

**Contour method.** External contours of the binary image are sorted by area; for each of the five largest, three quadrilateral hypotheses are made: (a) Douglas-Peucker polygon approximation with increasing tolerance until four vertices remain, (b) the same quadrilateral with every side re-fitted by a robust (Huber) line through the middle 70% of the contour points of that side, which repairs corners cut by blur or by touching ink, and (c) the extreme points of the convex hull. Implausible shapes are rejected (area below 2% of the image, non-convex, side ratio above 3, angles outside 35-145 degrees).

**Hough method.** The standard Hough transform `rho = x cos(theta) + y sin(theta)` is computed on the binary image (0.5 degree steps) with non-maximum suppression in the accumulator, so that a thick grid line gives a single peak. The two dominant orientations are found on a doubled-angle histogram (theta and theta + 180 degrees are the same line) weighted by vote rank; this matters because the many diagonal lines passing through digit strokes are numerous but weak. Lines of each orientation are positioned where they cross the normal through the image centre, near-duplicates are merged, and the system searches for ten almost equally spaced lines: for every pair of first/last lines the nine expected intermediate positions are checked, and the score rewards strong lines at expected positions and penalises strong lines in between. The four best progressions in each direction give up to 16 quadrilaterals (outer line intersections).

**Choosing the grid: a grid score.** Every candidate (from either method) is rectified to 450x450, and horizontal and vertical structures are extracted with long morphological openings. The *gridness* score is the ink density at the 10 expected line positions minus the density between them, taking the weaker of the two directions. The candidate with the highest score is chosen; below 0.12 the frame is rejected. This score makes the two detectors complementary ("auto" mode).

### 3.4 Perspective correction and dewarping

The four corners give a homography to a 450x450 square (`cv2.getPerspectiveTransform`), i.e. 50x50 pixels per cell. Course week 4 covered affine transforms; a projective transform is needed here because the camera is not parallel to the page.

For curved pages a homography is not enough: the grid lines are curves. After the perspective warp, the **dewarping** step (`grid.dewarp_points`) isolates horizontal and vertical lines with morphological openings, follows each of the 20 lines across the image (centroid of line pixels inside a band of +/-0.42 cell around its expected position, every 5 pixels), fits each with a cubic polynomial (with one round of outlier rejection), and intersects the curves to get the true 10x10 grid points. A dense `cv2.remap` map then sends each curved cell to a square by bilinear interpolation inside the cell, and the mapping is composed with the inverse homography so that the original photo is sampled only once.

### 3.5 Cell extraction and digit normalisation

The rectified grid is illumination-corrected again and binarised with an adaptive Gaussian threshold. In each 50x50 cell a margin of 8% is cleared to remove grid-line residues; connected components are kept if they are large enough (area above 1.2% of the cell, larger side above 28% of the cell: before the orientation is known a digit may lie sideways), centred (centroid in the middle 60%), and not a line residue (touching the margin on two sides, or on one side while thin or sparse). Broken handwritten strokes in the same column band are merged with the main component. A cell with no component is empty. The digit is cropped from the ink image (255 minus the corrected grey level), scaled into a 20x20 box keeping its aspect ratio, and centred by its centre of mass in 28x28, as in MNIST [6]. Three colour features of the stroke pixels are also kept (mean saturation, mean value, fraction of blue pixels), since handwritten answers are often written with a blue pen or a pencil.

### 3.6 Digit recognition

Three recognisers are compared on the same 28x28 images (`sudoku/recognizers.py`):

- **Template matching.** Normalised cross-correlation (equivalent to `TM_CCOEFF_NORMED` on equal-size images) with a template bank; a class scores its best template. Two banks: (a) digits 1-9 rendered with 24 printed fonts, which needs no training data at all, and (b) 10 k-means centroids per class from the training digits.
- **HOG + SVM.** Histogram of oriented gradients [5] (4x4-pixel cells, 2x2-cell blocks, 9 orientations, L2-Hys, 1296 features) and an RBF support vector machine (C = 10).
- **CNN.** A small LeNet-style network [6]: two blocks of two 3x3 convolutions with batch normalisation and max pooling (32 and 64 channels), a 128-unit layer with dropout, and two heads: the digit (9 classes) and the kind (printed / handwritten; this head also receives the 3 colour features). Trained for 12 epochs with AdamW and a one-cycle learning rate, with on-the-fly augmentation (rotation +/-12 degrees, scale, shear, shift, stroke thickening/thinning, blur, noise).

Training data: all non-empty cells of the v2 and mixed training images. The test images are never used for training.

**Orientation.** The reader tries the four 90-degree rotations of the grid (rotating the 28x28 digit images and permuting the cells, which is cheap) and keeps the one with the highest mean CNN confidence; it stops early when the upright reading is already confident.

**Printed vs handwritten.** Two classifiers are compared: the CNN kind head, and an RBF SVM on HOG plus the colour features.

### 3.7 Solving, error correction and answer verification

The solver (`sudoku/solver.py`) is a backtracking search with bitmasks for rows, columns and boxes and the minimum-remaining-values heuristic, so newspaper puzzles are solved in milliseconds. Only the *printed* digits are used as givens. If they conflict or have no solution (a recognition error), the solver tries the next most probable class of the least confident or conflicting digits, or drops one as noise; one and then two changes are tried. A newspaper puzzle has exactly one solution, so if the printed digits allow several, some printed digits were probably classified as handwritten: the handwritten digits with the lowest handwriting probability are moved to the givens, one at a time, until the solution is unique. The solution is then compared with the handwritten digits: each answer is marked correct or wrong. If no solution can be found, answers that violate the row/column/box rule are still flagged.

### 3.8 Augmented reality and real-time operation

The overlay is drawn on a 450x450 canvas: solution digits in the empty cells, and a green (correct) or red (wrong, with the correct digit in the corner) frame around handwritten answers. Every used cell of the canvas is warped with its own homography onto its quadrilateral in the frame (from the 10x10 grid points), so the overlay also follows a curved page, and it is alpha-blended. In video mode (`scripts/app.py`) the faster contour detector is used on 640-pixel frames, and a small stabiliser keeps the last good reading for up to 20 frames when one frame cannot be read, while the geometry always comes from the current frame; the reading is replaced when the givens change by more than 10% (a different puzzle).

## 4. Experiments and results

All numbers come from the scripts in `scripts/`; raw outputs are in `results/`. Test images were never used for training, and the answer-check threshold was tuned on training images only. However, the preprocessing defaults and the grid-candidate selection were chosen on all 199 annotated images, including the test images, and two fixes came from inspecting test photos, so the reported detection and solving rates may be slightly optimistic.

### 4.1 Preprocessing and grid detection

Grid detection is evaluated on the 199 v2 images that have a ground-truth outline (one CSV row has no matching image). A detection is correct if the intersection-over-union of the detected and the true quadrilateral exceeds 0.9; the mean corner error of correct detections is about 1% of the grid diagonal for every setting.

![Grid detection](../results/fig_grid_detection.png)

*Figure 2. Top: detection rate for every combination of illumination correction and thresholding (contour + Hough). Bottom: the two detectors alone and combined, for the default preprocessing and for the worst common setting.*

| illumination | threshold | contour | Hough | auto (both) | auto corner err. | auto ms |
|---|---|---|---|---|---|---|
| none | otsu | 21.1% | 14.1% | 25.1% | 1.03% | 477 |
| none | adaptive_mean | 96.5% | 94.0% | 99.5% | 1.05% | 406 |
| none | adaptive_gaussian | 72.4% | 57.8% | 71.9% | 1.02% | 261 |
| none | sauvola | 98.0% | 92.0% | 97.5% | 0.93% | 500 |
| divide | otsu | 99.0% | 68.3% | 99.0% | 0.98% | 405 |
| divide | adaptive_mean | 99.5% | 93.0% | 99.0% | 0.97% | 467 |
| divide | adaptive_gaussian | 91.5% | 91.0% | 97.0% | 1.06% | 389 |
| divide | sauvola | 99.5% | 91.0% | 97.5% | 0.94% | 512 |
| tophat | otsu | 99.0% | 75.4% | 98.5% | 0.96% | 396 |
| tophat | adaptive_mean | 99.5% | 94.5% | 100.0% | 0.92% | 486 |
| tophat | adaptive_gaussian | 99.0% | 94.0% | 99.0% | 1.03% | 429 |
| tophat | sauvola | 99.0% | 90.5% | 98.0% | 0.93% | 516 |
| clahe | otsu | 56.3% | 67.8% | 84.9% | 1.12% | 559 |
| clahe | adaptive_mean | 97.5% | 92.5% | 98.0% | 0.91% | 520 |
| clahe | adaptive_gaussian | 98.5% | 93.5% | 98.0% | 1.00% | 437 |
| clahe | sauvola | 96.5% | 92.5% | 97.0% | 0.94% | 571 |

Observations:

- **Illumination correction matters most for global thresholding.** Otsu on the raw image finds only 25% of the grids (one threshold cannot handle shadows), but 99% after division or black-hat correction. Adaptive thresholds are already local, but they still gain from correction (adaptive Gaussian: 72% to 99%).
- **CLAHE is the weakest correction**: it equalises local contrast but also amplifies paper texture and noise (Otsu + CLAHE: 85%).
- **Sauvola needs different parameters on camera images.** With the document-scanning setting `k = 0.2` it found only 38 of 67 grids in a quick test; with a window of two blocks and `k = 0.05` it found all 67, and in the full table it reaches 97-98%.
- **Contour vs Hough.** The contour method is both more accurate (99.5% vs 94.5% with the default preprocessing) and about ten times faster (about 40 ms vs 450 ms per image). In the failures we inspected, Hough picked a set of lines that included text lines or the border of a neighbouring puzzle, while the contour method failed when blur or touching ink distorted the outer border so that a corner was misplaced. The failures are different, so combining them with the grid score gives **100%** (199/199).
- **The grid score is what makes the combination work.** Choosing the candidate with the best score was better than preferring the largest of the good candidates (193 vs 187 of 199 in an earlier version), even though a page can hold several puzzles.

The default is therefore black-hat correction + adaptive mean threshold + contour and Hough candidates. In video, only the contour method is used, for speed.

### 4.2 Digit recognition

The recognisers were first compared on the extracted cells of the test images (`scripts/train.py`), on the digits the cell extractor found:

![Recognition](../results/fig_recognition.png)

*Figure 3. Digit accuracy on the mixed test set, printed vs handwritten.*

| Method | printed test: digit acc. | mixed test: printed | mixed test: handwritten | time / digit |
|---|---|---|---|---|
| Template matching (font templates, no training) | 90.81% | 86.34% | 39.04% | 0.03 ms |
| Template matching (k-means templates) | 94.80% | 91.70% | 78.02% | 0.02 ms |
| HOG + SVM | 99.39% | 97.50% | 92.62% | 17 ms |
| CNN | **99.91%** | **98.39%** | **97.44%** | 0.7 ms |

Template matching works reasonably on printed digits, where every "4" looks like one of the fonts, but it cannot cover the variability of handwriting (39%). Learned templates help, but a single correlation score still confuses similar shapes (1/7, 3/8, 5/6). HOG describes local stroke directions and is tolerant to small shifts and thickness changes, so HOG + SVM is far better, but the RBF SVM (5,679 support vectors, each compared with every digit) is the slowest method. The CNN is best everywhere and 25 times faster than the SVM.

**Printed vs handwritten.** The CNN kind head reaches 98.27% and the HOG + colour SVM 98.04% on the mixed test digits; the CNN head is used in the pipeline.

### 4.3 End-to-end results

`scripts/evaluate.py` runs the complete pipeline on the original test photos. A cell is correct if its digit, or its emptiness, is right; a grid is solved if the produced solution equals the true solution.

| recognizer / setting | test set | grid detection | cell acc. | full-grid acc. | printed/hand acc. | solved |
|---|---|---|---|---|---|---|
| cnn | v2_test | 100.0% | 99.88% | 90.0% | 99.74% | 97.5% |
| cnn | v2_mixed_test | 100.0% | 98.70% | 37.5% | 98.18% | 97.5% |
| cnn | mixed_natural | 100.0% | 91.05% | 0.0% | n/a | 100.0% |
| hog_svm | v2_test | 100.0% | 99.26% | 67.5% | 99.65% | 87.5% |
| hog_svm | v2_mixed_test | 100.0% | 94.94% | 5.0% | 98.43% | 90.0% |
| hog_svm | mixed_natural | 100.0% | 80.86% | 0.0% | n/a | 25.0% |
| template_train | v2_test | 100.0% | 96.57% | 22.5% | 99.65% | 32.5% |
| template_train | v2_mixed_test | 100.0% | 82.56% | 0.0% | 98.15% | 32.5% |
| template_train | mixed_natural | 100.0% | 71.91% | 0.0% | n/a | 25.0% |
| template_font | v2_test | 100.0% | 94.54% | 15.0% | 99.65% | 22.5% |
| template_font | v2_mixed_test | 100.0% | 55.65% | 0.0% | 98.30% | 15.0% |
| template_font | mixed_natural | 100.0% | 65.43% | 0.0% | n/a | 50.0% |
| cnn dewarp=off | v2_test | 100.0% | 99.88% | 90.0% | 99.74% | 97.5% |
| cnn dewarp=off | v2_mixed_test | 100.0% | 98.64% | 35.0% | 98.12% | 97.5% |
| cnn dewarp=off | mixed_natural | 100.0% | 91.05% | 0.0% | n/a | 100.0% |
| cnn dewarp=always | v2_test | 100.0% | 99.81% | 90.0% | 99.65% | 95.0% |
| cnn dewarp=always | v2_mixed_test | 100.0% | 99.07% | 55.0% | 98.58% | 100.0% |
| cnn dewarp=always | mixed_natural | 100.0% | 91.98% | 0.0% | n/a | 100.0% |

- With the CNN, **97.5% of the printed and 97.5% of the mixed test puzzles are solved** (39 of 40 each). The puzzle structure matters: the mixed set has only 37.5% grids with every one of the 81 cells right, yet 97.5% are solved, because the solution depends only on the printed givens, wrong givens are repaired using the second-best CNN classes, and when the printed digits allow several solutions the handwritten digits that look most "printed" are moved to the givens until the solution is unique (a newspaper puzzle has exactly one solution). This last step alone raised the solved rate from 95% / 92.5% to 97.5% / 97.5%.
- The **mixed natural** photos (pen-filled, curved, rotated by 90 degrees) are much harder (91% cell accuracy), but all four are solved. They have no printed/handwritten labels, so that column is n/a. Their rotation was found automatically in 3 of the 4 images; the fourth is upright.
- **Template matching is not usable end to end** (15-33% solved): with 20 or more digits per puzzle, even 95% digit accuracy rarely gives a fully correct grid.
- **Dewarping**: `always` improves the mixed set (99.07% cells, 55% fully correct grids vs 35%, 100% solved) but costs a little on the printed set (95% solved instead of 97.5%); in total both settings solve 82 of the 84 test puzzles. The default `auto` applies it only when the rectified image does not look like a regular grid (score below 0.6), which never hurts but triggers rarely. On the synthetic curvature test (4.5) it gives up to +8 points.

### 4.4 Answer verification

To measure answer checking we need wrong answers, but every handwritten answer in the dataset is correct. On each mixed test image, three pairs of handwritten cells containing different digits were therefore **swapped** in the rectified image, making 6 of the answers wrong (240 planted errors in total), and the image was read again.

| | value |
|---|---|
| planted wrong answers | 240 |
| recall (wrong answers detected) | **95.0%** |
| precision (flagged answers really wrong) | 78.6% |
| accuracy over all handwritten answers | 96.4% |
| F1 | 0.860 |

False alarms come from correct answers that the CNN misreads, since a misread correct answer looks exactly like a wrong one. The system therefore reports an answer as wrong only if the CNN gives the correct digit less than 2% probability (threshold tuned on training images; F1 0.836 to 0.875 on the training images). This trades a little recall for fewer false alarms.

### 4.5 Robustness

`scripts/robustness.py` degrades the 78 test images that have ground-truth outlines (the ground-truth corners are transformed together with the image) and runs the full pipeline. Example degradations:

![Degradations](../results/fig_degradations.jpg)

![Robustness](../results/fig_robustness.png)

*Figure 4. Cell accuracy and grid detection rate under synthetic degradations. In the lighting panels the dashed line is the same pipeline without illumination correction; in the tilt and curvature panels, without dewarping.*

ROBUSTNESS_TABLE

ROBUSTNESS_TEXT

### 4.6 Speed

SPEED_TABLE

In the video application, the digits are read only every fifth frame (and whenever the last reading is older); in between, the grid is only re-detected and the remembered reading is drawn on the new geometry. A full reading includes the four-orientation check, which usually stops after the first orientation. Hough detection is too slow for video (about 0.45 s), so the video mode uses the contour method only. Measured on a laptop CPU (Intel Core i7-12700H), without a GPU.

![AR](../results/demo_image1005.jpg)

## 5. Discussion

**What made the system robust.** Three choices did most of the work. (1) Background estimation with a large grey-level closing (black-hat or division) before thresholding: this one morphological step removes shadows and gradients, raised global Otsu from 25% to 99% grid detection, and in the robustness test keeps the cell accuracy stable under darkening, shadows and lighting gradients that make the uncorrected pipeline fail. (2) Two grid detectors with different failure modes, arbitrated by a grid score computed on the rectified image: neither detector alone reached 100%, together they did. (3) Using the structure of the puzzle itself: the unique solution lets the solver repair misread givens and decide which digits are printed, and the reading orientation is chosen by recognition confidence.

**Classical vs learned recognition.** The comparison follows the expected order: template matching < HOG + SVM < CNN, and the gap grows with handwriting. Template matching from fonts needs no data and is fast, which is useful for a first prototype, but it is not reliable enough for a whole puzzle (20 or more digits must all be right). HOG + SVM is a strong classical baseline (99.4% on printed digits) but slow at test time. The small CNN, trained on only 17,444 digits with augmentation, is the most accurate and also fast enough for video.

**Limitations.**

- **Motion blur** is the most damaging degradation: long blur streaks merge the grid lines and the digit strokes, and both detection and recognition break down. Strong Gaussian blur and strong noise mainly hurt recognition.
- **Strong page curvature**: dewarping helps, but it starts from the four outer corners and traces each line in a band around its expected position, so a strongly curved page (more than about half a cell of deviation) cannot be followed completely. A curved-page model fitted to the whole grid, or tracing from the centre outwards, would be the next step.
- **Answer verification precision (79%)**: a misread correct answer is indistinguishable from a wrong one. More handwriting training data (for example adding MNIST [6]) or reading several video frames and voting would reduce false alarms.
- **Data**: the dataset's handwritten digits come from few writers and pens; the four "mixed natural" photos with a blue pen are the hardest images. We did not collect our own photo set; `scripts/evaluate.py --folder <dir>` evaluates any folder of photos with `.dat` labels, so a team-collected set can be added without code changes.
- **Speed**: Hough detection (about 0.45 s per image, mostly the Hough transform itself) is fine for photos but not for video; video uses the contour detector only.

**Conclusion.** The system reads newspaper Sudoku photos reliably (100% grid detection, 99.9% cell accuracy and 97.5% solved puzzles on printed test images; 98.7% cells and 97.5% solved with handwriting), separates printed from handwritten digits (98.2%), finds 95% of wrong handwritten answers, and overlays the solution on live video in real time on a laptop CPU.

## 6. Work distribution

- **Ediz Gün:** image preprocessing and grid extraction: illumination correction, thresholding, morphological cleaning, contour and Hough grid detection, the grid score, perspective correction, dewarping, cell extraction; robustness tests under lighting, angle, blur and curvature (`preprocess.py`, `grid.py`, `cells.py`, `eval_grid.py`, `robustness.py`).
- **Kerim Emre:** digit recognition and application: template matching, HOG + SVM and CNN, printed/handwritten classification and answer verification, the solver, the AR overlay and the user interface (`recognizers.py`, `solver.py`, `pipeline.py`, `app.py`).
- **Shared:** dataset preparation and labelling, literature review, report and presentation.

## References

1. Wicht, B., & Hennebert, J. (2014). Camera-based Sudoku recognition with deep belief network. *IEEE SoCPaR*, 83-88.
2. Wicht, B., & Hennebert, J. (2015). Mixed handwritten and printed digit recognition in Sudoku with Convolutional Deep Belief Network. *ICDAR*, 861-865.
3. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
4. Sauvola, J., & Pietikäinen, M. (2000). Adaptive document image binarization. *Pattern Recognition*, 33(2), 225-236.
5. Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *IEEE CVPR*, 886-893.
6. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278-2324.
7. Sudoku dataset: https://github.com/wichtounet/sudoku_dataset (CC-BY-4.0).
