| Bit accuracy (%) after | trained on `none` | trained on `rotation` | trained on `salt_and_pepper_noise` |
|---|---|---|---|
| none | 99.8 | 99.2 | 99.9 |
| gaussian_noise 0.01 | 99.4 | 99.0 | 99.8 |
| gaussian_noise 0.03 | 87.2 | 98.0 | 99.0 |
| gaussian_noise 0.05 | 71.6 | 95.6 | 96.0 |
| salt_and_pepper_noise 0.01 | 98.0 | 99.1 | 99.9 |
| salt_and_pepper_noise 0.03 | 90.3 | 98.8 | 99.8 |
| salt_and_pepper_noise 0.05 | 83.5 | 98.4 | 99.8 |
| gaussian_blur 0.5 | 52.5 | 99.2 | 93.2 |
| gaussian_blur 1 | 50.5 | 99.1 | 50.5 |
| gaussian_blur 2 | 50.5 | 98.9 | 50.5 |
| median_blur 3 | 51.2 | 99.0 | 48.8 |
| median_blur 5 | 50.5 | 98.7 | 51.8 |
| median_blur 7 | 50.5 | 97.6 | 50.5 |
| cropout 0.1 | 89.5 | 84.5 | 90.3 |
| cropout 0.3 | 73.1 | 70.5 | 74.3 |
| cropout 0.5 | 64.0 | 62.2 | 65.0 |
| dropout 0.2 | 58.7 | 77.9 | 81.8 |
| dropout 0.4 | 54.2 | 64.7 | 71.3 |
| dropout 0.6 | 52.5 | 57.3 | 64.3 |
| rotation 10 | 50.5 | 98.1 | 52.5 |
| rotation 20 | 50.5 | 89.6 | 50.5 |
| rotation 30 | 50.4 | 71.8 | 50.5 |
| scaling 0.6 | 50.5 | 99.1 | 50.5 |
| scaling 1.5 | 51.0 | 99.2 | 79.3 |
| scaling 2 | 51.0 | 99.2 | 79.3 |
| **PSNR (dB)** | **41.5** | **28.4** | **36.9** |
