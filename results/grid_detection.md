Grid detection on 199 images (success = IoU with ground truth > 0.9)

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
