"""Measure trained models on every image of a test folder, at several attack strengths.

    python evaluate.py --test-dir data/DIV2K_valid_HR --runs runs/full --out results/full

Writes metrics.json, a markdown table and one figure per model. A checkpoint of the first version of this repository (best_model_*.pth)
also works: pass the file with --checkpoint and add --legacy.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import torch
from torch.utils.data import DataLoader

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from main import build_models, set_legacy  # noqa: E402
from models.blocks.noise_layer import NoiseLayer  # noqa: E402
from train import evaluate  # noqa: E402
from utils.dataset import CustomDataset  # noqa: E402

STRENGTHS = {
    'none': [None],
    'gaussian_noise': [0.01, 0.03, 0.05],
    'salt_and_pepper_noise': [0.01, 0.03, 0.05],
    'gaussian_blur': [0.5, 1.0, 2.0],
    'median_blur': [3, 5, 7],
    'cropout': [0.1, 0.3, 0.5],
    'dropout': [0.2, 0.4, 0.6],
    'rotation': [10.0, 20.0, 30.0],
    'scaling': [0.6, 1.5, 2.0],
}
ORIGINAL_CONFIG = {'dim': 64, 'num_stages': 3, 'num_heads': 4, 'window_size': 8, 'watermark_length': 64, 'image_size': 128}


def load(path, device, legacy=False):
  checkpoint = torch.load(path, map_location=device, weights_only=True)
  config = checkpoint.get('config', ORIGINAL_CONFIG)
  set_legacy(config.get('legacy', legacy))
  encoder, decoder = build_models(config, device)
  encoder.load_state_dict(checkpoint['encoder_state'])
  decoder.load_state_dict(checkpoint['decoder_state'])
  return encoder.eval(), decoder.eval(), config


@torch.no_grad()
def save_figure(encoder, decoder, dataset, attack, device, path, rows=3):
  noise_layer = NoiseLayer()
  strength = STRENGTHS[attack][-1]
  fig, axes = plt.subplots(rows, 4, figsize=(11, 2.9 * rows))
  for row in range(rows):
    image, bits = (t.unsqueeze(0).to(device) for t in dataset[row])
    marked = encoder(image, bits)
    attacked = noise_layer(marked, attack_type=attack, strength=strength)
    accuracy = ((decoder(attacked) > 0).float() == bits).float().mean().item() * 100
    panels = [(image, 'original'), (marked, 'watermarked'), (((marked - image) * 10 + 0.5), 'difference x10'),
              (attacked, f'{attack} {strength or ""}: {accuracy:.0f}% bits')]
    for ax, (panel, title) in zip(axes[row], panels):
      ax.imshow(panel[0].cpu().permute(1, 2, 0).clamp(0, 1).numpy())
      ax.set_title(title, fontsize=9)
      ax.axis('off')
  fig.savefig(path, dpi=110, bbox_inches='tight')
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--test-dir', type=Path, required=True)
  parser.add_argument('--runs', type=Path, help='folder written by main.py')
  parser.add_argument('--checkpoint', type=Path, nargs='*', default=[])
  parser.add_argument('--attacks', nargs='+', default=list(STRENGTHS), choices=list(STRENGTHS))
  parser.add_argument('--legacy', action='store_true')
  parser.add_argument('--out', type=Path, default=Path('results/latest'))
  args = parser.parse_args()

  paths = [*args.checkpoint, *(sorted(args.runs.glob('*.pth')) if args.runs else [])]
  if not paths:
    parser.error('no checkpoint found: pass --runs or --checkpoint')
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  args.out.mkdir(parents=True, exist_ok=True)

  results = {}
  for path in paths:
    encoder, decoder, config = load(path, device, args.legacy)
    dataset = CustomDataset(args.test_dir, config['image_size'], config['watermark_length'], fixed_watermarks=True)
    loader = DataLoader(dataset, batch_size=16)
    accuracy = {}
    for attack in args.attacks:
      for strength in STRENGTHS[attack]:
        psnr, value = evaluate(encoder, decoder, NoiseLayer(), loader, device, attack, strength)
        accuracy[attack if strength is None else f'{attack} {strength:g}'] = round(value, 2)
    results[path.stem] = {'config': config, 'test_images': len(dataset), 'psnr': round(psnr, 2), 'bit_accuracy': accuracy}
    attack = path.stem if path.stem in STRENGTHS else 'none'
    save_figure(encoder, decoder, dataset, attack, device, args.out / f'{path.stem}.png')
    print(path.stem, f'PSNR {psnr:.2f} dB', accuracy, flush=True)

  (args.out / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
  names = list(results)
  lines = ['| Bit accuracy (%) after | ' + ' | '.join(f'trained on `{n}`' for n in names) + ' |', '|---' * (len(names) + 1) + '|']
  lines += [f'| {attack} | ' + ' | '.join(f'{results[n]["bit_accuracy"][attack]:.1f}' for n in names) + ' |'
            for attack in results[names[0]]['bit_accuracy']]
  lines.append('| **PSNR (dB)** | ' + ' | '.join(f'**{results[n]["psnr"]:.1f}**' for n in names) + ' |')
  (args.out / 'table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
  main()
