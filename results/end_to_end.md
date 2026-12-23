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

Answer verification (planted wrong answers: 240): precision 0.786, recall 0.950, accuracy 0.964, F1 0.860

