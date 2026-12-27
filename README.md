# RoWSFormer: custom reproduction

Hides a 64-bit watermark in an image so that it can still be read after the image is rotated, blurred or damaged by noise. PyTorch reproduction of
*RoWSFormer: A Robust Watermarking Framework with Swin Transformer for Enhanced Geometric Attack Resilience* (Weitong Chen, Yuheng Li,
[arXiv:2409.14829](https://arxiv.org/abs/2409.14829)).

> Independent reproduction, not the authors' code. The results below are not the paper's results.

```
image + 64 bits → encoder (U-Net of Swin Transformer blocks) → watermarked image → attack → decoder → 64 bits
```

## Results

Two numbers matter: **PSNR** says how close the watermarked image is to the original (above about 35 dB the difference is hard to see), and **bit
accuracy** says how much of the watermark is recovered (50 % is guessing).

### Full-size model

`dim 64`, 128 × 128 images, 64 bits, trained on one Colab T4 GPU in 2 h 10 min for the three models (one run each, phases 1 and 2 shared):
750 DIV2K images, 10 + 10 + 15 epochs, batch size 4, learning rate 2e-4. Tested on the 100 DIV2K validation images. All strengths are in
[table.md](results/full/table.md); the run itself is in [the notebook](notebook/rowsformer.ipynb).

| Bit accuracy (%) after | Trained without attack | Trained on salt and pepper | Trained on rotation |
|---|---|---|---|
| No attack | 99.8 | 99.9 | 99.2 |
| Gaussian noise, σ 0.05 | 71.6 | 96.0 | 95.6 |
| Salt and pepper, 5 % of pixels | 83.5 | 99.8 | 98.4 |
| Gaussian blur, σ 1 | 50.5 | 50.5 | 99.1 |
| Median blur, 5 × 5 | 50.5 | 51.8 | 98.7 |
| 30 % of the area erased | 73.1 | 74.3 | 70.5 |
| 40 % of the values erased | 54.2 | 71.3 | 64.7 |
| Shrunk to 60 % and back | 50.5 | 50.5 | 99.1 |
| Rotation, 10° | 50.5 | 52.5 | 98.1 |
| Rotation, 20° | 50.5 | 50.5 | 89.6 |
| Rotation, 30° | 50.4 | 50.5 | 71.8 |
| **PSNR (dB)** | **41.5** | **36.9** | **28.4** |

![Original, watermarked, difference and image after the attack](results/full/none.png)

What it shows:

- **Without an attack the model is almost perfect**: 99.8 % of the bits are read back and the watermark is invisible at 41.5 dB.
- **Training on an attack is what gives resistance to it.** Without it, blur, shrinking or a 10° rotation bring the watermark down to 50 %, which is guessing.
- **Rotation training also protects against blur and shrinking**, which it never saw: rotations up to 20°, blur and shrinking keep 89–99 % of the bits.
  A likely reason is that rotating resamples the image, so the model has to avoid fine pixel patterns.
- **It costs image quality**: 28.4 dB, and the watermark shows as a colour shift ([picture](results/full/rotation.png)).
- **30° is not solved** (72 %), although angles up to 30° were in the training. Erasing parts of the image is a weakness of all three models.

## Usage

```bash
pip install -r requirements.txt
```

Get [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) (the `LR_x8` files are enough for the small model: 75 MB in total), then:

```bash
# small model on a CPU
python main.py --train-dir data/DIV2K_train_LR_x8 --out runs/small --dim 16 --image-size 64 --batch-size 8 --lr 5e-4 --epochs 10 6 8
python evaluate.py --test-dir data/DIV2K_valid_LR_x8 --runs runs/small --out results/small

# full size, needs a GPU
python main.py --train-dir data/DIV2K_train_HR --out runs/full
python evaluate.py --test-dir data/DIV2K_valid_HR --runs runs/full --out results/full

python -m pytest
```

## Method

One model is trained per attack, in three phases. The bits come first and image quality later, because hiding nothing at all
would already give a perfect image.

| Phase | Image loss | Watermark loss | Range loss | Attack | Epochs (full size) |
|---|---|---|---|---|---|
| 1. Learn to write and read bits | 0 | 1 | 0.5 | none | 10 |
| 2. Make the watermark invisible | 1 | 1 | 0.5 | none | 10 |
| 3. Resist one attack | 5 | 1 | 0.5 | the chosen one | 15 |

## Citation

```bibtex
@article{chen2024rowsformer,
  title   = {RoWSFormer: A Robust Watermarking Framework with Swin Transformer for Enhanced Geometric Attack Resilience},
  author  = {Chen, Weitong and Li, Yuheng},
  journal = {arXiv preprint arXiv:2409.14829},
  year    = {2024}
}
```
