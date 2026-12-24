| recognizer / setting | test set | grid detection | cell acc. | full-grid acc. | printed/hand acc. | solved |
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

Answer verification (planted wrong answers: 240): precision 0.823, recall 0.971, accuracy 0.973, F1 0.891

| speed setting | ms / frame | FPS |
|---|---|---|
| video 640px: full reading (contour) | 70.0 | 14.3 |
| video 640px: tracking frame (contour) | 16.8 | 59.5 |
| video 640px: app average (1 reading + 4 tracking frames) | 27.4 | 36.5 |
| photo 1000px: full reading (contour + Hough, auto dewarp) | 335.0 | 3.0 |
