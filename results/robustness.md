Robustness on 78 test images (CNN recognizer, default settings: black-hat illumination correction, automatic dewarping)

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
