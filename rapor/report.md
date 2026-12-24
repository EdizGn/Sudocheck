# Robust Camera-Based Sudoku Recognition, Answer Verification and Augmented Reality Solving Under Real-World Conditions

**Course:** CENG471 – Introduction to Image Processing (Tech. Elect.), 2026–2027 Fall Semester, Term Project Report

**Group:** Ediz Gün (student no: `[TO FILL]`), Kerim Emre Ulusoy (student no: `[TO FILL]`)

**Repository:** https://github.com/EdizGn/Sudocheck (submitted version: `[TO FILL: tag or commit]`)

> **Draft.** Open items: student numbers, submitted version, the points marked TO CONFIRM (sections 2.3 and 8), the learning outcomes in section 8 (each member writes their own), and a test with our own photos (section 7).

## Abstract

We present a system that reads a Sudoku puzzle from a photo or live video, separates the printed givens from the reader's handwritten answers, solves the puzzle, checks the answers and draws the result back onto the paper. The grid is found with a contour-based and a Hough-based detector whose candidates are ranked by a grid score after morphological background correction and adaptive thresholding; perspective and page curvature are corrected; digits are recognised with template matching, HOG + SVM and a small two-headed CNN, which we compare. A backtracking solver repairs recognition errors, and uses the fact that a published puzzle has exactly one solution to decide which digits are givens. In video, the evidence of successive readings is fused before solving. On the public dataset of Wicht and Hennebert the grid is found in all 199 annotated images. On the 40 test puzzles the CNN pipeline reads 99.88% of the cells of the printed version and 98.64% of the version filled with handwritten digits, and solves 95.0% and 97.5% of the puzzles. 97.1% of planted wrong answers are found, with a precision of 82.3%. The live application processes 640x480 video at 19.1 frames per second on a laptop CPU.

**Keywords:** document image analysis, adaptive thresholding, mathematical morphology, Hough transform, perspective correction, digit recognition, HOG, convolutional neural network, augmented reality, Sudoku

## 1. Introduction

### 1.1 Motivation and problem definition

Sudoku puzzles printed in newspapers are a convenient test bed for a complete camera-based document reading system. The grid is a strong geometric structure that must be found under perspective, page curvature, shadows and blur; the 81 cells must be segmented exactly; and the digits are a mix of printed givens and the reader's handwritten answers. The practical use is direct: a reader who points a phone or webcam at a half-finished puzzle wants to know which answers are wrong, without typing the puzzle into a program. The same steps (find a ruled form, rectify it, separate print from handwriting, validate the content against rules) occur in the reading of paper forms.

- **Input:** a colour photo or video frame that contains a 9x9 Sudoku grid, possibly together with other page content.
- **Output:** the 81 cells (empty, printed digit or handwritten digit), the solution, a verdict for every handwritten answer (correct, wrong, or not verifiable), and the input image with this information projected onto the paper.

### 1.2 Questions and how they are measured

| | Question | Measured by | Section |
|---|---|---|---|
| Q1 | Which illumination correction, threshold and detector find the grid most reliably? | grid detection rate (IoU > 0.9), corner error | 6.2 |
| Q2 | How do template matching, HOG + SVM and a CNN compare on printed and on handwritten digits? | digit accuracy, time per digit | 6.3 |
| Q3 | How reliable is the complete system, and how does it compare with published results on the same images? | cell accuracy, full-grid accuracy, solved puzzles | 6.4 |
| Q4 | Can wrong handwritten answers be found without accusing the reader of mistakes they did not make? | precision, recall, F1 on planted errors | 6.5 |
| Q5 | How far can lighting, blur, noise, tilt and curvature degrade before the system fails? | detection rate and cell accuracy per degradation level | 6.6 |
| Q6 | Does the system run in real time, and does combining several frames help? | time per frame, share of frames with the correct solution | 6.7 |

*Table 1. Research questions and their measures.*

### 1.3 Scope and assumptions

The page contains at least one complete 9x9 grid with visible outer lines that covers at least 2% of the image; the digits are 1 to 9; the puzzle has exactly one solution, as published puzzles do. Notes written small into a cell ("pencil marks"), other grid sizes and several puzzles read at once are outside the scope. Answers are assumed to be written inside their cell.

**Own work and external components.** We implemented the preprocessing chain, both grid detectors on top of OpenCV primitives, the grid score, dewarping, cell extraction, the template matcher, the network architecture and its training, the solver with error correction, the answer check, the frame fusion and the AR overlay. External components are the libraries in Table 5 (among them OpenCV's thresholds, morphology and warping, scikit-image's Hough accumulator and HOG, scikit-learn's SVM and PyTorch), and the dataset [7]. No pretrained weights are used: `models/cnn.pt` is trained by `scripts/train.py`.

### 1.4 Organisation

Section 2 reviews related work, section 3 explains the methods, section 4 the data, section 5 the software. Section 6 reports the experiments, section 7 discusses them, section 8 lists the individual contributions and section 9 concludes.

## 2. Related work

### 2.1 Sudoku recognition

**Wicht and Hennebert (2014, 2015)** [1, 2] wrote the reference work for this problem and published the dataset we use. Their aim was to read Sudoku photos taken with ordinary phones. The grid is found with the Canny detector and a progressive probabilistic Hough transform; line segments are merged by connected-component analysis, and the best cluster of line intersections (ideally 100) gives the grid; digits are isolated by contour detection. The 2014 system classifies them with a Deep Belief Network. The 2015 system addresses grids that contain both printed and handwritten digits and learns the features with a convolutional DBN. The first author's thesis [8, Table 5.1] reports both systems on the same split that we use (160 training and 40 test images): 98.79% of the cells and 82.5% of the grids are right on the printed version, 99.14% and 92.5% on the mixed one. The author attributes more than 70% of the errors on the printed set to detection (a digit seen in an empty cell or the reverse), not to classification. Two limits matter to us: the system recognises which digit is written but does not decide *who* wrote it, so it cannot check answers, and the mixed set needs its own "more aggressive" detection heuristics because it is known in advance that no cell is empty. We use one configuration for both sets.

**Suh and Manmatharaj (2019)** [9] also target mixed printed and handwritten digits. They use adaptive thresholding and contour and Hough processing in OpenCV and a CNN trained on MNIST and Char74K, and report 98% accuracy on 100 photos of their own. The photos are not published and it is not stated whether the figure counts digits, cells or grids, so it cannot be compared directly.

**Narayanaswamy, Ma and Shrivastava (2019)** [10] compare classifiers for Sudoku digits: k-nearest neighbours (at best 93.2%), SVMs with three kernels (at best 93.2%) and CNNs with one to four convolutional layers (98.4 to 99.6%, best with three), and compare arc-consistency algorithms for the solver. It is a preprint, and the accuracies are for isolated digits rather than photos. It supports two of our choices: a shallow CNN is enough, and backtracking with the minimum-remaining-values heuristic is a suitable solver.

**Tsai et al. (2022)** [11] detect the horizontal and vertical lines and the outer frame of puzzle cards with the Hough transform, read the digits with a CNN trained on MNIST and solve the puzzle by backtracking. We could only read the abstract, which gives no accuracy figures.

### 2.2 Building blocks

Sauvola and Pietikäinen [4] introduced the local threshold that we compare with global and adaptive-mean thresholds; it was designed for scanned documents, and section 6.2 shows that its usual parameter must be changed for camera images. Dalal and Triggs [5] introduced HOG for pedestrian detection; its local contrast normalisation is what makes it attractive for unevenly lit digits. LeCun et al. [6] showed that convolutional networks learn better digit features than hand-designed ones, and introduced MNIST, whose size and centring convention we adopt. The morphological and geometric operations follow Gonzalez and Woods [3].

### 2.3 Existing applications

| Project (author) | Licence | Relevant files | Grid | Digits | Difference to our system |
|---|---|---|---|---|---|
| [sudoku_recognizer](https://github.com/wichtounet/sudoku_recognizer) (B. Wicht) | MIT | `include/detector.hpp`, `include/image_utils.hpp` | Canny + Hough | (C)DBN | code of [1, 2]; no answer check |
| [AI_Sudoku](https://github.com/neeru1207/AI_Sudoku) (neeru1207) | CC0-1.0 | `BoardExtractor.py`, `KNN.py`, `CNN.py` | photo to board | KNN (default) or CNN | desktop GUI for printed puzzles |
| [OpenCV-Sudoku-Solver](https://github.com/murtazahassan/OpenCV-Sudoku-Solver) (M. Hassan) | none stated | `utlis.py`, `sudukoMain.py` | adaptive threshold, largest quadrilateral contour | Keras CNN | tutorial; one detector, equal cell split |
| [OpenCV Sudoku Solver and OCR](https://pyimagesearch.com/2020/08/10/opencv-sudoku-solver-and-ocr/) (A. Rosebrock) | tutorial | – | blur, adaptive threshold, largest four-point contour | CNN trained on MNIST | cells below 3% ink are empty; `py-sudoku` solver |

*Table 2. Examined applications. We read their documentation and, for `utlis.py`, the source; no code or model of these projects is used.* `[TO CONFIRM by both members]`

### 2.4 What we take from this

| Approach | Assumption | Cost | Strength | Weakness for this problem |
|---|---|---|---|---|
| Largest quadrilateral contour | outer border is closed and unbroken | low | fast enough for video | a blurred or touching border moves a corner |
| Hough lines | lines are straight | high | tolerates gaps in the border | follows text lines or a neighbouring puzzle; fails on curved pages |
| Template matching | digits look like the templates | lowest | needs no training data | cannot cover handwriting |
| HOG + SVM | local stroke directions identify the digit | high at test time | strong with little data | cost grows with the number of support vectors |
| CNN / CDBN | representative training data | training once, low at test time | best on handwriting | needs labelled data and augmentation |

*Table 3. Alternative approaches and what they assume.*

The published systems choose one grid detector and stop at reading or solving. Our work differs in three points: two detectors with different weaknesses are combined by a score computed on the rectified image; print and handwriting are separated, so that the reader's answers can be *checked*; and the uniqueness of the solution is used as evidence, both to repair misread givens and to decide which digits are givens.

## 3. Methodology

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

The corrected image is binarised with ink = 255. Compared methods: global **Otsu**, OpenCV **adaptive mean** and **adaptive Gaussian** thresholds (block size about 1/30 of the image), and **Sauvola** [4], `T = m (1 + k (s/R - 1))` with `k = 0.05`, `R = 128` and a window of two blocks (section 6.2 explains why not the usual `k = 0.2`), computed with box filters for the local mean `m` and standard deviation `s`. A 2x2 opening removes salt noise, a 2x2 closing bridges one-pixel gaps in grid lines, and connected components smaller than about 1/40000 of the image are removed.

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

Input of every recogniser is the 28x28 image of section 3.5 with values in [0, 1]; output is a score for each of the nine classes (`sudoku/recognizers.py`).

**Template matching** (`TemplateMatcher`). Image `x` and template `t` are reduced to zero mean and unit norm, and compared by the normalised cross-correlation

`r(x, t) = Σ (x_i - mean(x)) (t_i - mean(t)) / (||x - mean(x)|| · ||t - mean(t)||)`,

which is `TM_CCOEFF_NORMED` for images of equal size and does not change when brightness or contrast change linearly. The score of a class is its best template. We compare two banks: (a) the digits 1 to 9 rendered with 24 printed fonts, which needs no training data, and (b) ten k-means centroids per class computed from the training digits.

**HOG + SVM** (`hog_features`, `HogSvm`). Gradient orientations are collected in 9 bins over cells of 4x4 pixels, weighted by gradient magnitude; blocks of 2x2 cells are normalised (L2-Hys). With 7x7 cells there are 6x6 overlapping blocks, so the feature has 6 · 6 · 4 · 9 = 1296 values. An SVM with the RBF kernel `K(u, v) = exp(-γ ||u - v||²)` and C = 10 classifies it. Its test cost is proportional to the number of support vectors (5,519 here).

**CNN** (`build_cnn`, `CNN`). A LeNet-style network [6]:

```
28x28x1 -> [conv 3x3, 32] x2 -> max pool -> [conv 3x3, 64] x2 -> max pool -> 128 units, dropout 0.3
                                                                       |-> digit head: 9 classes
                                         3 stroke colour features -----+-> kind head: printed / handwritten
```

Every convolution is followed by batch normalisation and ReLU. Both heads share the features and are trained together with the loss `L = CE(digit) + 0.5 · CE(kind)`, with AdamW, batches of 128 and a one-cycle learning rate (maximum 0.003) for 12 epochs. Each batch is augmented with random rotation (±12°), scale, shear, shift, thicker or thinner strokes (grey-level dilation and erosion), blur and noise. The number of epochs was chosen on held-out training puzzles (section 6.3).

**Orientation.** The reader tries the four 90° rotations of the grid (the 28x28 images are rotated and the cells permuted, which is cheap) and keeps the one with the highest mean CNN confidence. It stops after the first when the upright reading is already confident (mean above 0.97).

**Printed or handwritten.** Two classifiers are compared: the kind head of the CNN, and an RBF SVM on HOG plus the three colour features.

### 3.7 Solving, error correction and answer check

**Solver** (`solver.solve`). Rows, columns and boxes keep a 9-bit mask of the digits they contain, so the candidates of a cell are `~(row | col | box)`. The search always continues in the empty cell with the fewest candidates (minimum remaining values, MRV):

```
solve():
    if no empty cell: report solution
    cell = empty cell with the fewest candidates        # 0 candidates: dead end
    for d in candidates(cell):
        place d in the three masks;  solve();  remove d
```

The worst case is exponential, but newspaper puzzles take well below a millisecond to a few milliseconds. To test uniqueness the search continues until a second solution is found. If the node budget runs out first, the result is "unknown", not "unique".

**Repairing misread givens** (`solve_with_correction`). Only printed digits are givens. If they contradict each other or have no solution, at least one was misread. The candidates for repair are the conflicting cells and then the least confident ones; each is replaced by its second or third most probable class or dropped as noise, first one at a time, then in pairs, in the order of the lost confidence.

**Using uniqueness** (`SudokuReader.decide`). If the givens allow several solutions, some printed digits were probably taken for handwriting. The handwritten digits with the lowest P(handwritten) are moved to the givens one at a time until the solution is unique.

**Using the answers as evidence** (`reconcile`). One wrong given can also leave exactly one solution, which is then wrong. The sign of this is that many answers contradict it at once. If at least three do, each of the ten most doubtful givens is tentatively turned into an answer or replaced by its second most probable digit. The change is kept only if the solution is still unique and agrees with at least three more answers, so that real mistakes of the reader do not overturn a correct given.

**Answer check** (`check_answers`). With a unique solution `s`, the answer `a` in a cell is *correct* if `a = s`. It is *wrong* only if, in addition to `a ≠ s`, the recogniser gives the digit `s` a probability below τ = 0.02: a badly written correct answer looks exactly like a mistake, and it is worse to accuse the reader wrongly. Without a unique solution an answer can be refuted (it breaks a rule, or no solution contains it) but never confirmed; it is then shown as *not verifiable*.

### 3.8 Augmented reality and video

**Overlay** (`draw_overlay`). Solution digits and verdict frames are drawn on a 450x450 canvas with an opacity mask. Every cell of the canvas is warped with its own homography onto its quadrilateral in the image, given by the 10x10 grid points, so the overlay follows a curved page, and is blended as `I' = (1 - α) I + α C`. Green frames mark correct answers, red ones wrong answers (with the right digit in the corner), amber ones answers that cannot be verified. The solution is drawn only if it is unique.

**Video** (`sudoku/tracking.py`). Detecting the grid is needed on every frame, reading 81 cells is not. `LiveTracker` reads the digits on every fifth frame, and on every frame until a solution is known; in between it only detects the grid (contour method, 640-pixel frames) and draws the known result on the new geometry.

**Fusing readings** (`ReadingFusion`). One frame can be blurred, so its reading is only a vote. For every cell we keep exponentially decaying sums over the readings `t` of the presence `n_t` ∈ {0, 1}, the class probabilities `p_t` and the probability of handwriting `h_t`:

`W ← λW + 1,  N ← λN + n_t,  P ← λP + n_t p_t,  H ← λH + n_t h_t`,  with λ = 0.8.

A cell contains a digit if `N / W > 0.5`; its class probabilities are `P / N` and its handwriting probability is `H / N`. The puzzle is solved from these averages. With λ = 0.8 a newly written answer needs four readings (about 20 frames) to appear. A reading that agrees with the average on fewer than 70% of the common digits is ignored as a bad frame; three in a row mean that a different puzzle is in view, and the memory is cleared.

**Orientation while moving.** The detector orders the corners by their position in the image, so "top left" jumps to another corner when the page is turned past 45°. `align_points` therefore chooses, among the four orders, the one closest to the grid points of the previous frame.

## 4. Datasets and preparation

### 4.1 Source and properties

All experiments use the public **Sudoku dataset** of Wicht and Hennebert [7] (images CC-BY-4.0, code MIT; the grid outlines were contributed to it by a GitHub user, "Lars @panexe"). The photos were taken in Swiss newspapers with several older and newer phones, with shadows, blur, perspective and bent pages.

| Set | Images | Printed digits | Handwritten digits | Empty cells | Use |
|---|---|---|---|---|---|
| v2 train | 160 | 4,656 | – | 8,304 | training |
| v2 test | 40 | 1,156 | – | 2,084 | test |
| mixed train | 160 | 4,622 | 8,338 | – | training |
| mixed test | 40 | 1,156 | 2,084 | – | test, answer check |
| mixed natural | 4 | not labelled | not labelled | – | extra test: puzzles really filled in with a pen |

*Table 4. The dataset. Counts are taken from the label files.*

All files are JPEG colour images. 155 of the 200 v2 photos have 640x480 pixels, 35 have 960x1280 and the rest lie in between (up to 1280x1280). Each image has a `.dat` file with the 81 digits (0 = empty). A puzzle has 23 to 39 givens. The classes are balanced: in the mixed images each digit occurs exactly nine times per grid, and in the v2 training images between 454 (digit 6) and 567 (digit 8) times. `outlines_sorted.csv` gives the four grid corners of the v2 images, our ground truth for detection. In a mixed image, a cell is labelled *printed* if it is filled in the v2 version of the same puzzle and *handwritten* otherwise.

**What "handwritten" means here.** The mixed images are synthetic: their authors filled the empty cells with distorted **MNIST** digits [6], drawn in one of six ink colours and slightly blurred [8, section 5.2]. This has two consequences. Results on this set measure MNIST-style handwriting pasted into real photos, not real pens on newsprint; only the four *natural* photos show the latter. And MNIST must not be added to the training data, because the test images contain MNIST digits and we cannot tell which ones; this would leak test samples into training.

### 4.2 Partitions and leakage

We keep the split of the dataset. No file name of a test image occurs in a training list (checked for all four lists). A v2 photo and its mixed version show the same puzzle and are always on the same side. Decisions about the recogniser (number of epochs, τ) use training puzzles only; for the epochs every fifth training puzzle was held out, *by puzzle*, so that the two versions of one puzzle never end up on different sides.

### 4.3 From photos to training digits

`scripts/build_cells.py` detects and rectifies each grid, extracts the 81 cells and stores the normalised digits with their labels (`data/cells_*.npz`): 17,495 (9,274 printed and 8,221 handwritten) training digits.

The labels must be aligned with the photo, and some photos are rotated by 90° or 180° relative to their label file. Our first version compared the pattern of empty cells. While checking the training errors we found that this is not sufficient: the pattern of givens is often symmetric, so a rotated grid matches as well, and a mixed grid has no empty cell at all. As a result, four v2 training photos and one test photo (`image1024`) had wrong labels, and two mixed training photos were cut one column off. The rotation is now the one in which font templates, which need no training, agree best with the labels. An aligned training image reaches at least 36% agreement and a misaligned one at most 15% (chance is 11%), so images below 25% are taken from the ground-truth outline or, if that fails too, left out. This concerned one image of 320 (`image1015`). Test images are never left out.

## 5. Implementation

### 5.1 Environment

| Component | Version | Used for | Licence |
|---|---|---|---|
| Python | 3.14 | – | PSF |
| OpenCV (`opencv-python`) | 5.1.0 | image I/O, thresholds, morphology, contours, warping, drawing, window | Apache-2.0 |
| NumPy / SciPy | 2.5.5 / 1.18.1 | arrays | BSD-3 |
| scikit-image | 0.26.0 | HOG, Hough accumulator | BSD-3 |
| scikit-learn | 1.10.0 | SVM, scaling | BSD-3 |
| PyTorch | 2.15.0 (CPU) | CNN | BSD-3 |
| Pillow | 13.0.0 | rendering the font templates | MIT-CMU |
| Matplotlib | 3.11.2 | report figures | PSF-based |

*Table 5. Software. The exact versions are pinned in `requirements.txt`.*

The recognition, end-to-end, robustness, video and speed results in this report were measured on a laptop with an Intel Core i7-10750H (6 cores), 16 GB of memory and Windows 10; no GPU was used. The times in the grid detection table (Table 7) come from another laptop (Intel Core i7-12700H).

### 5.2 Architecture

```
photo / frame -> preprocess.py -> grid.py ---------> cells.py -------> recognizers.py -> solver.py --> pipeline.py
                 background,      contour + Hough,   81 cells ->       templates, SVM,   solve,        draw_overlay
                 threshold,       grid score,        28x28 digits,     CNN (digit,       repair,       (AR)
                 morphology       homography,        stroke colour     printed / hand)   check
                                  dewarping
                                        video: tracking.py fuses readings and keeps the geometry (app.py)
```

*Figure 2. Modules and data flow.*

| File | Main functions / classes | Method section |
|---|---|---|
| `sudoku/preprocess.py` | `illumination_correction`, `preprocess` | 3.1, 3.2 |
| `sudoku/grid.py` | `contour_candidates`, `hough_candidates`, `gridness`, `detect_grid`, `rectify`, `dewarp_points` | 3.3, 3.4 |
| `sudoku/cells.py` | `cell_features`, `normalize_digit` | 3.5 |
| `sudoku/recognizers.py` | `TemplateMatcher`, `HogSvm`, `KindSvm`, `CNN` | 3.6 |
| `sudoku/solver.py` | `solve`, `solve_with_correction`, `check_answers` | 3.7 |
| `sudoku/pipeline.py` | `SudokuReader.read`, `SudokuReader.decide`, `draw_overlay` | 3.6–3.8 |
| `sudoku/tracking.py` | `ReadingFusion`, `LiveTracker`, `align_points` | 3.8 |
| `scripts/app.py` | live application and user interface | 3.8 |

*Table 6. From method to code.*

`scripts/` also holds the experiments, `tests/` the unit tests, `models/` the trained models, `results/` all tables and figures.

### 5.3 The application

`scripts/app.py` takes a webcam, a video file or a photo. The status line tells the user what the system knows: no grid, reading, solved with the number of correct and wrong answers, or several solutions possible (a printed digit is missing). Keys: `m` switches between solving, checking and both; `p` shows the processing stages next to the image (rectified grid, binary image, digits read); space freezes the frame; `r` forgets the puzzle; `d` toggles dewarping; `s` saves the frame; `q` quits.

### 5.4 Installation and a representative run

```
git clone https://github.com/EdizGn/Sudocheck && cd Sudocheck
py -3 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\app.py --source results\test_video.mp4      # or no --source: webcam
```

The CNN is part of the repository, so the application runs without training. Reproducing the experiments needs the dataset (836 MB) and the steps listed in the README. The 16 unit tests (`python -m unittest discover tests`) cover the solver, the repair of misread givens, the answer check, the fusion of readings and the tracker; they need neither the dataset nor a camera.

## 6. Experiments and results

### 6.1 Protocol

All numbers come from the scripts in `scripts/`; the raw outputs are in `results/`. Each table states its images and settings. The models were trained on the training puzzles only (section 4.2). *Grid detection* counts a grid as found if the intersection over union (IoU) of the detected and the true quadrilateral exceeds 0.9. The other measures are defined where they are used. Choices that were made with the test images in view are listed in section 7.

### 6.2 Preprocessing and grid detection

Grid detection is evaluated on the 199 v2 images that have a ground-truth outline (one CSV row has no matching image). A detection is correct if the intersection-over-union of the detected and the true quadrilateral exceeds 0.9; the mean corner error of correct detections is about 1% of the grid diagonal for every setting.

![Grid detection](../results/fig_grid_detection.png)

*Figure 3. Top: detection rate for every combination of illumination correction and thresholding (contour + Hough). Bottom: the two detectors alone and combined, for the default preprocessing and for the worst common setting.*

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

*Table 7. Grid detection rate on 199 images; corner error of the correct detections in percent of the grid diagonal; time per image.*

Observations:

- **Illumination correction matters most for global thresholding.** Otsu on the raw image finds only 25% of the grids (one threshold cannot handle shadows), but 99% after division or black-hat correction. Adaptive thresholds are already local, but they still gain from correction (adaptive Gaussian: 72% to 99%).
- **CLAHE is the weakest correction**: it equalises local contrast but also amplifies paper texture and noise (Otsu + CLAHE: 85%).
- **Sauvola needs different parameters on camera images.** With the document-scanning setting `k = 0.2` it found only 38 of 67 grids in a quick test; with a window of two blocks and `k = 0.05` it found all 67, and in the full table it reaches 97-98%.
- **Contour vs Hough.** The contour method is both more accurate (99.5% vs 94.5% with the default preprocessing) and about ten times faster (about 40 ms vs 450 ms per image). In the failures we inspected, Hough picked a set of lines that included text lines or the border of a neighbouring puzzle, while the contour method failed when blur or touching ink distorted the outer border so that a corner was misplaced. The failures are different, so combining them with the grid score gives **100%** (199/199).
- **The grid score is what makes the combination work.** Choosing the candidate with the best score was better than preferring the largest of the good candidates (193 vs 187 of 199 in an earlier version), even though a page can hold several puzzles.

The default is therefore black-hat correction + adaptive mean threshold + contour and Hough candidates. In video, only the contour method is used, for speed.

### 6.3 Digit recognition

The recognisers are compared on the digits that the cell extractor finds in the test images (`scripts/train.py`): 1,154 digits of the printed set and 3,236 of the mixed set. *Digit accuracy* is the share of these digits that get the right class.

![Recognition](../results/fig_recognition.png)

*Figure 4. Digit accuracy on the mixed test set, printed and handwritten digits.*

| Method | printed test set | mixed test: printed | mixed test: handwritten | time / digit |
|---|---|---|---|---|
| Template matching (font templates, no training) | 85.01% | 85.52% | 38.98% | 0.0071 ms |
| Template matching (k-means templates) | 91.33% | 92.19% | 77.96% | 0.0062 ms |
| HOG + SVM | 98.53% | 98.96% | 93.66% | 5.0 ms |
| CNN | **99.91%** | **99.91%** | **98.08%** | 0.35 ms |

*Table 8. Recognition of extracted digits.*

- **Template matching** works on print, where every "4" looks like one of the fonts, but not on handwriting. Learned templates double the accuracy on handwriting; still, one correlation score per image confuses similar shapes (1/7, 3/8, 5/6).
- **HOG + SVM** describes local stroke directions and tolerates small shifts and changes in thickness, so it is far better. It is also the slowest method, because each digit is compared with 5,519 support vectors.
- **The CNN** is best on every set and about 14 times faster than the SVM. The training errors we looked at were mostly small or faint handwritten digits and look-alikes such as 3/5, 5/8, 4/9 and 9/1.
- **Printed or handwritten:** the kind head of the CNN and the SVM on HOG and colour both reach 99.13%. We use the CNN head, because it costs no second classifier.

**Number of epochs.** On 3,522 digits of held-out training puzzles, 12 epochs gave 97.70% on handwritten digits and 24 epochs 97.82%, with the same accuracy on printed digits. The difference is two digits, so we kept 12.

### 6.4 End-to-end results

`scripts/evaluate.py` runs the complete pipeline on the original test photos. A cell is right if its digit, or its emptiness, is right; a grid is right if all 81 cells are; a puzzle is solved if the produced solution equals the true one.

| recogniser / setting | test set | grid detection | cell acc. | full-grid acc. | printed/hand acc. | solved |
|---|---|---|---|---|---|---|
| cnn | v2_test | 100.0% | 99.88% | 90.0% | 99.65% | 95.0% |
| cnn | v2_mixed_test | 100.0% | 98.64% | 30.0% | 98.46% | 97.5% |
| cnn | mixed_natural | 100.0% | 91.36% | 0.0% | n/a | 100.0% |
| hog_svm | v2_test | 100.0% | 99.38% | 77.5% | 99.57% | 90.0% |
| hog_svm | v2_mixed_test | 100.0% | 95.74% | 12.5% | 98.89% | 92.5% |
| hog_svm | mixed_natural | 100.0% | 81.79% | 0.0% | n/a | 50.0% |
| template_train | v2_test | 100.0% | 96.82% | 25.0% | 99.48% | 47.5% |
| template_train | v2_mixed_test | 100.0% | 83.27% | 2.5% | 98.58% | 47.5% |
| template_train | mixed_natural | 100.0% | 74.69% | 0.0% | n/a | 25.0% |
| template_font | v2_test | 100.0% | 94.57% | 15.0% | 99.48% | 22.5% |
| template_font | v2_mixed_test | 100.0% | 55.80% | 0.0% | 98.64% | 20.0% |
| template_font | mixed_natural | 100.0% | 64.81% | 0.0% | n/a | 75.0% |
| cnn dewarp=off | v2_test | 100.0% | 99.88% | 90.0% | 99.65% | 95.0% |
| cnn dewarp=off | v2_mixed_test | 100.0% | 98.61% | 30.0% | 98.40% | 97.5% |
| cnn dewarp=off | mixed_natural | 100.0% | 91.36% | 0.0% | n/a | 100.0% |
| cnn dewarp=always | v2_test | 100.0% | 99.78% | 90.0% | 99.57% | 92.5% |
| cnn dewarp=always | v2_mixed_test | 100.0% | 98.83% | 42.5% | 98.64% | 97.5% |
| cnn dewarp=always | mixed_natural | 100.0% | 93.21% | 0.0% | n/a | 100.0% |

*Table 9. End-to-end results on 40 printed, 40 mixed and 4 natural photos. "dewarp" is "auto" unless stated.*

- **Few cells are wrong, and most puzzles are solved anyway.** On the mixed set only 30.0% of the grids have all 81 cells right, but 97.5% are solved: the solution depends only on the givens, misread givens are repaired, and uniqueness helps to decide which digits are givens.
- **The unsolved printed puzzles.** In `image73` one given is not found by the cell extractor, and in `image1073` a printed 1 is read as a 7 and taken for handwriting. In both cases the remaining givens allow several solutions, and the system says so instead of drawing one of them.
- **The natural photos** (real pen, curved page, three of them rotated by 90°) are much harder (91.36% of the cells), but all four are solved.
- **Template matching is not usable end to end.** A puzzle has at least 23 givens, and even with 97% cell accuracy (k-means templates) fewer than half of the puzzles are solved.
- **Dewarping** always switched on helps the mixed set (98.83% of the cells and 42.5% complete grids, against 98.61% and 30.0% without) and costs one solved puzzle on the printed set. The default `auto` applies it only if the rectified image does not look like a regular grid (score below 0.6), which is rare on these photos. The synthetic curvature test in section 6.6 shows a clearer gain.

**Comparison with published results.** Wicht [8, Table 5.1] reports the same two measures on the same 40 + 40 test images:

| System | printed: cells | printed: grids | mixed: cells | mixed: grids |
|---|---|---|---|---|
| System I: DBN [8] | 98.68% | 82.5% | 97.01% | 65.0% |
| System II: convolutional DBN [8] | 98.79% | 82.5% | **99.14%** | **92.5%** |
| Ours: CNN | **99.88%** | **90.0%** | 98.64% | 30.0% |

*Table 10. Comparison on the same test images.*

Our system is better on the printed set and worse on the mixed one. On the printed set most errors in [8] come from detection, which is where our two detectors and the cell extraction pay off. On the mixed set the published system uses detection heuristics that rely on every cell being filled, while ours uses one configuration for both sets and must also decide between print and handwriting. The large difference in complete grids comes from how the errors are spread: about 44 wrong cells of 3,240 fall into 28 different grids here, while the errors in [8] are concentrated in three grids. Handwriting is therefore the clearest target for improvement.

### 6.5 Answer check

Every handwritten answer in the dataset is correct, so wrong answers have to be made. On each mixed test image three pairs of handwritten cells with different digits were **swapped** in the rectified image, which makes six answers wrong (240 in total), and the image was read again. An answer counts as detected if it is marked wrong. *Precision* is the share of marked answers that are really wrong, *recall* the share of wrong answers that are marked.

| planted wrong answers | recall | precision | F1 | accuracy over all answers |
|---|---|---|---|---|
| 240 | 97.1% | 82.3% | 0.891 | 97.3% |

*Table 11. Answer check with planted errors.*

False alarms are correct answers that the CNN misreads, since a misread correct answer looks like a wrong one. The threshold τ of section 3.7 trades a little recall for fewer of them. It was tuned on training images with an earlier version of the CNN and was not tuned again. As all six errors per image are planted at random, the figures describe isolated mistakes, not a reader who has followed a wrong path through the whole puzzle.

### 6.6 Robustness

`scripts/robustness.py` degrades the 78 test images that have ground-truth outlines (the outlines are transformed together with the image) and runs the full pipeline: 29 conditions, some of them also without illumination correction or without dewarping. Blur is given in pixels for an image with a longer side of 1000.

![Degradations](../results/fig_degradations.jpg)

*Figure 5. The degradations on one test image.*

![Robustness](../results/fig_robustness.png)

*Figure 6. Cell accuracy and grid detection under synthetic degradations. The dashed lines are the same pipeline without illumination correction (lighting) or without dewarping (tilt, curvature).*

| condition | level | grid detection | cell acc. | full-grid acc. | without illum. corr. (det / cell) | without dewarping (det / cell) |
|---|---|---|---|---|---|---|
| clean | 0 | 100.0% | 99.26% | 60.3% | 94.9% / 90.25% | 100.0% / 99.24% |
| dark | 0.5 | 100.0% | 99.08% | 57.7% | 71.8% / 55.38% |  |
| dark | 0.3 | 100.0% | 99.03% | 53.8% | 34.6% / 33.44% |  |
| overexposed | 1.5 | 96.2% | 94.11% | 46.2% | 84.6% / 87.62% |  |
| shadow | 0.4 | 98.7% | 98.16% | 62.8% | 85.9% / 77.59% |  |
| shadow | 0.6 | 97.4% | 96.83% | 60.3% | 70.5% / 65.54% |  |
| shadow | 0.8 | 87.2% | 86.97% | 59.0% | 38.5% / 44.89% |  |
| gradient | 0.5 | 100.0% | 99.22% | 61.5% | 79.5% / 72.41% |  |
| gradient | 0.75 | 98.7% | 98.05% | 62.8% | 71.8% / 65.42% |  |
| gaussian blur sigma | 1 | 100.0% | 99.24% | 61.5% |  |  |
| gaussian blur sigma | 2 | 98.7% | 97.83% | 55.1% |  |  |
| gaussian blur sigma | 3 | 98.7% | 96.38% | 44.9% |  |  |
| gaussian blur sigma | 4 | 98.7% | 88.10% | 25.6% |  |  |
| motion blur px | 8 | 100.0% | 98.83% | 53.8% |  |  |
| motion blur px | 16 | 88.5% | 76.45% | 6.4% |  |  |
| motion blur px | 24 | 42.3% | 34.08% | 0.0% |  |  |
| noise sigma | 10 | 100.0% | 99.24% | 62.8% |  |  |
| noise sigma | 25 | 97.4% | 93.53% | 20.5% |  |  |
| noise sigma | 40 | 97.4% | 83.79% | 9.0% |  |  |
| tilt deg | 15 | 97.4% | 97.26% | 57.7% |  | 97.4% / 97.14% |
| tilt deg | 30 | 97.4% | 97.15% | 44.9% |  | 97.4% / 96.88% |
| tilt deg | 45 | 89.7% | 89.13% | 26.9% |  | 89.7% / 85.11% |
| tilt deg | 55 | 2.6% | 5.16% | 0.0% |  | 2.6% / 3.58% |
| in-plane rotation deg | 20 | 98.7% | 97.64% | 55.1% |  |  |
| in-plane rotation deg | 45 | 96.2% | 94.46% | 35.9% |  |  |
| in-plane rotation deg | 90 | 100.0% | 98.21% | 39.7% |  |  |
| curvature | 0.03 | 87.2% | 88.89% | 59.0% |  | 87.2% / 82.95% |
| curvature | 0.06 | 70.5% | 60.43% | 6.4% |  | 70.5% / 48.56% |
| curvature | 0.1 | 65.4% | 35.34% | 0.0% |  | 65.4% / 28.16% |

*Table 12. Robustness on 78 test images. Curvature counts a grid as found at IoU > 0.8, because a quadrilateral cannot match a curved outline; all others at 0.9.*

- **Lighting.** With illumination correction the cell accuracy stays at 99% down to a brightness gain of 0.3 and at 98% for a strong gradient. Without it, it falls to 33% and 65%. Only very hard shadows (strength 0.8) cost detection, with a rate of 87%.
- **Blur and noise.** Gaussian blur up to σ = 3 costs three points of cell accuracy; at σ = 4 the grid is still found in 99% of the images but the digits are lost first (88%). Noise behaves the same way (84% at σ = 40). Motion blur is the exception: at 16 pixels both detection (88%) and reading (76%) drop, and at 24 pixels most grids are lost, because a streak merges neighbouring lines.
- **Viewing angle.** Tilt up to 30° costs two points of cell accuracy, at 45° 90% of the grids are found, and at 55° the method fails completely. Rotation in the image plane costs at most five points (at 45°), since the orientation is searched for.
- **Curvature.** This is the weakest point. A displacement of 6% of the grid height reduces cell accuracy to 60%. Dewarping gains 6, 12 and 7 points at the three levels, but cannot recover a grid whose corners were already misplaced.

### 6.7 Video and speed

**Does fusing readings help?** Each of 16 mixed test puzzles was turned into a simulated hand-held video of 100 frames (`scripts/eval_video.py`): moving perspective, zoom, rotation and light, with sensor noise (σ = 12), a blurred stretch and bursts of motion blur (9 pixels) added. Two variants see the same frames and read equally often. The baseline shows the last reading that could be solved; the other one fuses the readings (section 3.8).

| overlay uses | grid found | correct solution shown | wrong solution shown | cell acc. | correct answers marked wrong |
|---|---|---|---|---|---|
| last solved reading | 86.9% | 52.9% | 1.8% | 81.0% | 16.9% |
| fused readings | 86.9% | **72.6%** | 4.7% | **91.7%** | **5.6%** |

*Table 13. Effect of fusing readings, in shares of the 1,600 frames.*

Fusion shows the correct solution much more often and accuses the reader wrongly a third as often. It has a cost: a wrong solution, once it is supported by several readings, also stays longer. All 75 frames with a wrong solution come from a single video (`image126`). The cause of such cases is a single handwritten digit taken for a given. The `reconcile` step of section 3.7 was added for them after we saw the first video results: it reduced the frames with a wrong solution on two problematic *training* videos from 43 to 25, but does not remove them.

| speed setting | ms / frame | FPS |
|---|---|---|
| video 640px: full reading (contour) | 70.0 | 14.3 |
| video 640px: tracking frame (contour) | 16.8 | 59.5 |
| video 640px: app average (1 reading + 4 tracking frames) | 27.4 | 36.5 |
| photo 1000px: full reading (contour + Hough, auto dewarp) | 335.0 | 3.0 |

*Table 14. Processing time on the laptop CPU, without display.*

The complete application, including drawing, needs 52 ms per frame on average on the test video `results/test_video.mp4`, that is 19.1 frames per second, and it shows a solution on all 200 frames. The median is 29 ms, but the frames in which digits are read take longer (95th percentile 158 ms), so the video is not perfectly even. The average is slower than Table 14 suggests because this puzzle is hard and filled with handwriting: solving it with a uniqueness test in Python takes 60 to 250 ms. Two measures brought the time down from 75 to about 50 ms per frame: the puzzle is solved only once per reading, from the fused evidence, and not at all if the digits have not changed.

![Application](../results/fig_app.jpg)

*Figure 7. Left: the live application with the processing stages (key `p`). Right: a test image in which two answers were swapped; both are marked red, with the right digit in the corner.*

## 7. Discussion

**What made the system robust.** (1) Estimating the background with a large grey-level closing before thresholding: this one morphological step raised global Otsu from 25% to 99% grid detection, and keeps the reading stable under light that makes the uncorrected pipeline fail. (2) Two grid detectors with different weaknesses and a score that chooses between them: neither reached 100% alone, together they did. (3) The structure of the puzzle: uniqueness lets the solver repair misread givens, decide which digits are givens, and say honestly when it cannot decide.

**Answers to the questions.** Q1: black-hat correction, adaptive mean threshold and both detectors. Q2: template matching < HOG + SVM < CNN, and the gap grows with handwriting. Q3: better than the published results on printed puzzles, worse on filled ones. Q4: 97% of the planted errors are found, but about one mark in six is a false alarm. Q5: the system tolerates bad light, moderate blur and tilt up to 45°; it does not tolerate long motion blur or strong curvature. Q6: about 19 frames per second, and fusion raises the share of frames with the correct solution from 52.9% to 72.6%.

**Checking the data was worth more than tuning the model.** The misaligned labels described in section 4.3 were found by asking why the CNN was wrong on images it had been trained on. They had also distorted the measured accuracy: with one rotated test image the CNN seemed to read 97.9% of the printed digits instead of 99.9%.

**Limitations.**

- **Small test sets.** One puzzle is 2.5% of a test set. For 38 of 40 solved puzzles the 95% confidence interval (Wilson) is 83% to 99%, so differences of one or two puzzles between settings mean nothing.
- **Some choices saw the test images.** The preprocessing defaults and the selection of the grid candidate were chosen on all 199 annotated images, and two early fixes came from looking at test photos. The need for `reconcile` was noticed on test videos, although it was developed on training images. The detection and solving rates may be slightly optimistic.
- **Handwriting is synthetic** (section 4.1). The four natural photos, with 91% cell accuracy, are a warning that real pens on newsprint are harder. We have not collected photos of our own yet; `scripts/evaluate.py --folder <dir>` evaluates any folder of photos with `.dat` labels.
- **The videos are simulated** from still photos, without rolling shutter, autofocus or exposure changes of a real camera.
- **Answer check.** A misread correct answer cannot be told from a wrong one. In video, several readings reduce the problem; for a photo it remains.
- **Curved pages.** Dewarping starts from the four outer corners and follows each line in a band around its expected position, so a line that deviates by more than about half a cell is lost.
- **Speed.** Hough detection is too slow for video, so the live mode uses the contour detector only and loses more grids (86.9% found in the degraded videos).

## 8. Individual contributions and learning outcomes

| Area | Ediz Gün | Kerim Emre Ulusoy |
|---|---|---|
| Research | thresholding, Hough transform, dewarping | digit recognition, Sudoku readers, existing applications |
| Data preparation | cell extraction | label alignment, training/validation split |
| Algorithm design and coding | `preprocess.py`, `grid.py`, `cells.py` | `recognizers.py`, `solver.py`, `pipeline.py`, `tracking.py`, `app.py`, unit tests |
| Experiments | grid detection (6.2), robustness (6.6) | recognition (6.3), end-to-end (6.4), answer check (6.5), video and speed (6.7) |
| Documentation | sections 3.1–3.5, 6.2, 6.6 | sections 2, 3.6–3.8, 4, 5, 6.3–6.5, 6.7 |
| Presentation | problem, preprocessing, grid detection; demo of the detection stages | recognition, solver, answer check, AR; live demo |

*Table 15. Responsibilities. `[TO CONFIRM by both members before submission: the table must describe what each member really did.]`*

**Tools.** `[TO CONFIRM: state here how AI coding assistants were used in the code and in this report, as the course requires sources and external help to be acknowledged.]`

**Learning outcomes, Ediz Gün:** `[TO FILL by Ediz]`

**Learning outcomes, Kerim Emre Ulusoy:** `[TO FILL by Kerim]`

## 9. Conclusion and future work

The system reads newspaper Sudoku photos reliably: every annotated grid is found, 99.88% of the cells of printed puzzles and 98.64% of filled ones are right, and 95.0% and 97.5% of the puzzles are solved. It separates print from handwriting, finds 97.1% of wrong answers and shows the result on live video at about 19 frames per second without a GPU. The comparison of methods confirmed that morphological background correction and the combination of two detectors matter most for finding the grid, and a small CNN for reading it.

Reasonable extensions are: real handwriting in the training and test data, collected and labelled by several writers; a page model fitted to the whole grid instead of a line-by-line dewarping; tracking the grid between frames (for example with optical flow), which would bridge blurred frames; and a faster solver, which now limits the slowest frames.

## References

1. Wicht, B., & Hennebert, J. (2014). Camera-based Sudoku recognition with deep belief network. *6th International Conference on Soft Computing and Pattern Recognition (SoCPaR)*, 83–88.
2. Wicht, B., & Hennebert, J. (2015). Mixed handwritten and printed digit recognition in Sudoku with Convolutional Deep Belief Network. *13th International Conference on Document Analysis and Recognition (ICDAR)*, 861–865. https://doi.org/10.1109/ICDAR.2015.7333884
3. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
4. Sauvola, J., & Pietikäinen, M. (2000). Adaptive document image binarization. *Pattern Recognition*, 33(2), 225–236.
5. Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *IEEE CVPR*, 886–893.
6. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
7. Wicht, B., & Hennebert, J. *Sudoku Dataset* [data set]. https://github.com/wichtounet/sudoku_dataset (CC-BY-4.0).
8. Wicht, B. (2017). *Deep Learning Feature Extraction for Image Processing* (Doctoral thesis No. 2048, chapter 5). University of Fribourg. https://baptiste-wicht.com/publication_store/phd_thesis.pdf
9. Suh, S. C., & Manmatharaj, A. D. (2019). An efficient machine learning technique to classify and recognize handwritten and printed digits of Sudoku puzzle. *International Journal of Advanced Computer Science and Applications*, 10(6). https://thesai.org/Downloads/Volume10No6/Paper_82-An_Efficient_Machine_Learning_Technique.pdf
10. Narayanaswamy, A., Ma, Y. P., & Shrivastava, P. (2019). Image detection and digit recognition to solve Sudoku as a constraint satisfaction problem. *arXiv:1905.10701*.
11. Tsai, P.-S., Wu, T.-F., Chen, J.-Y., & Huang, J.-F. (2022). Integrating of image processing and number recognition in Sudoku puzzle cards digitation. *Journal of Internet Technology*, 23(7), 1573–1584. https://doi.org/10.53106/160792642022122307012
12. Rosebrock, A. (2020). OpenCV Sudoku solver and OCR. *PyImageSearch*. https://pyimagesearch.com/2020/08/10/opencv-sudoku-solver-and-ocr/
