| Bit accuracy (%) after | trained on `none` | trained on `rotation` | trained on `salt_and_pepper_noise` |
|---|---|---|---|
| none | 95.1 | 92.2 | 94.7 |
| gaussian_noise 0.01 | 95.0 | 92.2 | 94.8 |
| gaussian_noise 0.03 | 94.3 | 91.6 | 94.2 |
| gaussian_noise 0.05 | 92.5 | 90.2 | 93.3 |
| salt_and_pepper_noise 0.01 | 94.6 | 92.2 | 94.8 |
| salt_and_pepper_noise 0.03 | 93.7 | 91.9 | 94.8 |
| salt_and_pepper_noise 0.05 | 92.5 | 91.5 | 94.7 |
| gaussian_blur 0.5 | 86.2 | 92.5 | 88.9 |
| gaussian_blur 1 | 64.0 | 93.0 | 69.3 |
| gaussian_blur 2 | 63.6 | 93.0 | 69.0 |
| median_blur 3 | 63.7 | 92.2 | 67.0 |
| median_blur 5 | 64.9 | 92.2 | 70.6 |
| median_blur 7 | 57.4 | 89.3 | 61.2 |
| cropout 0.1 | 90.5 | 83.5 | 90.4 |
| cropout 0.3 | 78.9 | 68.7 | 79.4 |
| cropout 0.5 | 67.5 | 60.3 | 67.8 |
| dropout 0.2 | 87.2 | 86.1 | 89.1 |
| dropout 0.4 | 77.4 | 76.9 | 79.6 |
| dropout 0.6 | 66.8 | 65.1 | 68.2 |
| rotation 10 | 54.2 | 92.3 | 56.2 |
| rotation 20 | 51.9 | 81.4 | 52.7 |
| rotation 30 | 51.3 | 60.3 | 51.0 |
| scaling 0.6 | 64.7 | 92.6 | 70.1 |
| scaling 1.5 | 82.7 | 92.5 | 86.5 |
| scaling 2 | 82.7 | 92.5 | 86.5 |
| **PSNR (dB)** | **32.4** | **28.0** | **30.7** |
