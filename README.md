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

### Small model, whole test set

`dim 16`, 64 × 64 images, 64 bits, trained on a CPU in about 90 minutes for the three models (one run each): 750 DIV2K images, 10 + 6 + 8 epochs, batch size 8,
learning rate 5e-4. Tested on the 100 DIV2K validation images. All strengths are in [table.md](results/small/table.md).

| Bit accuracy (%) after | Trained without attack | Trained on salt and pepper | Trained on rotation |
|---|---|---|---|
| No attack | 95.1 | 94.7 | 92.2 |
| Gaussian noise, σ 0.05 | 92.5 | 93.3 | 90.2 |
| Salt and pepper, 5 % of pixels | 92.5 | 94.7 | 91.5 |
| Gaussian blur, σ 1 | 64.0 | 69.3 | 93.0 |
| Median blur, 5 × 5 | 64.9 | 70.6 | 92.2 |
| 30 % of the area erased | 78.9 | 79.4 | 68.7 |
| 40 % of the values erased | 77.4 | 79.6 | 76.9 |
| Shrunk to 60 % and back | 64.7 | 70.1 | 92.6 |
| Rotation, 10° | 54.2 | 56.2 | 92.3 |
| Rotation, 20° | 51.9 | 52.7 | 81.4 |
| Rotation, 30° | 51.3 | 51.0 | 60.3 |
| **PSNR (dB)** | **32.4** | **30.7** | **28.0** |

![Original, watermarked, difference and rotated image](results/small/rotation.png)

What it shows:

- **Training on an attack is what gives resistance to it.** Without it, a 10° rotation destroys the watermark (54 %, close to guessing); with it, 92 % of the bits survive.
- **Rotation training also protects against blur and shrinking**, which it never saw. A likely reason is that rotating resamples the image, so the model
  has to avoid fine pixel patterns.
- **It costs image quality**: 28 dB instead of 32 dB. At this size the watermark is visible as a colour tint in both cases.
- **30° is not solved** (60 %), although angles up to 30° were in the training. Erasing parts of the image is a weakness of all three models.

### Full-size model, one image

From the [notebook](notebook/rowsformer.ipynb): `dim 64`, 128 × 128, 10 + 10 + 15 epochs.

| Trained and tested on | PSNR | Bit accuracy |
|---|---|---|
| no attack | 44.2 dB | 100 % |
| salt and pepper noise | 40.8 dB | 100 % |
| rotation | 30.3 dB | 90.6 % |

**These come from a single image**, and from code that had the two bugs described below. They show that the method works, not how well. Retraining at full size needs a GPU.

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

Image and range losses are mean squared errors, the watermark loss is binary cross-entropy. AdamW, learning rate 2e-4 with cosine decay, batch size 4. Phases 1 and 2 are the
same for all attacks and are trained once. After each phase the epoch with the best bit accuracy on 50 held-out training images is kept; the test images are never
used for that.

| Path | Content |
|---|---|
| `main.py`, `train.py` | Three-phase training, model selection |
| `evaluate.py` | Whole test set, eight attacks at several strengths, figures |
| `models/blocks/` | Encoder, decoder, and the noise layer with the differentiable attacks |
| `models/components/LCESTB.py` | Swin Transformer block with channel enhancement |
| `models/components/FETB.py` | Transformer block on frequencies (DCT) |
| `models/components/layers/` | Window attention, window shift, relative position bias |

### Two bugs of the first version

Swin Transformer cuts the image into windows and, in every second block, first shifts it by half a window so that neighbouring windows exchange
information. The shift must be undone afterwards. The first version of this code shifted by 4 pixels but moved back by 8, so the output was 4 pixels away from
the residual it was added to.

The frequency block had a smaller problem: 4 × 4 patches were flattened before the DCT, which made the transform one-dimensional. `tests/test_model.py`
covers both. `--legacy` restores the old behaviour, for checkpoints trained with it.

## Limits

- Shifted windows also mix pixels from opposite borders of the image. The original Swin Transformer hides them with an attention mask; this code does not.
- Each model is trained for one attack. Several attacks in a row, or JPEG compression, are not covered.

## Citation

```bibtex
@article{chen2024rowsformer,
  title   = {RoWSFormer: A Robust Watermarking Framework with Swin Transformer for Enhanced Geometric Attack Resilience},
  author  = {Chen, Weitong and Li, Yuheng},
  journal = {arXiv preprint arXiv:2409.14829},
  year    = {2024}
}
```
