"""Train one RoWSFormer model per attack with the 3-phase curriculum.

    python main.py --train-dir data/DIV2K_train_HR --out runs/full                             # settings of the README, needs a GPU
    python main.py --train-dir data/DIV2K_train_LR_x8 --out runs/small --dim 16 --image-size 64    # small version, runs on a CPU

The last 50 training images are held out to choose the best epoch. The test images are only used by evaluate.py.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.blocks.decoder import Decoder
from models.blocks.encoder import Encoder
from models.blocks.noise_layer import NoiseLayer
from models.components.FETB import FrequencyEnhancedBlock
from models.components.layers.swin_transformer import SwinTransformer
from train import train
from utils.dataset import CustomDataset, list_images
from utils.losses import WatermarkLoss

VALIDATION_IMAGES = 50


def set_legacy(legacy):
  """Choose between the corrected model and the behaviour of the first version, for checkpoints trained with it."""
  SwinTransformer.legacy_shift = legacy
  FrequencyEnhancedBlock.legacy_dct = legacy


def build_models(config, device):
  arguments = {key: config[key] for key in ('dim', 'num_stages', 'num_heads', 'window_size', 'watermark_length')}
  return Encoder(**arguments).to(device), Decoder(**arguments).to(device)


def train_all(attacks, config, train_loader, valid_loader, device, out):
  """Phases 1 and 2 use no attack, so they are the same for every model: train them once, then continue separately per attack."""
  torch.manual_seed(config['seed'])
  encoder, decoder = build_models(config, device)
  noise_layer = NoiseLayer()
  criterion = WatermarkLoss(lambda1=0.0, lambda2=1.0, lambda3=0.5)
  optimizer = torch.optim.AdamW([*encoder.parameters(), *decoder.parameters()], lr=config['lr'], weight_decay=0.001)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sum(config['epochs']) + 5, eta_min=1e-6)

  def run_phase(name, image_weight, attack, epochs, history):
    criterion.lambda1 = image_weight
    train(encoder, decoder, noise_layer, train_loader, valid_loader, criterion, optimizer, scheduler, device,
          num_epochs=epochs, attack_type=attack, history=history, phase=name)

  parts = (encoder, decoder, optimizer, scheduler)
  # Each step is saved as soon as it ends, so a run cut short (a Colab runtime taken back) continues where it stopped.
  shared_path = out / 'phases_1_2.pt'
  saved = torch.load(shared_path, map_location=device, weights_only=True) if shared_path.exists() else None
  if saved is not None and saved['config'] == config:
    shared, shared_history = saved['states'], saved['history']
    print(f'phases 1 and 2 loaded from {shared_path}', flush=True)
  else:
    shared_history = []
    run_phase('1-watermark', 0.0, 'none', config['epochs'][0], shared_history)
    run_phase('2-balanced', 1.0, 'none', config['epochs'][1], shared_history)
    shared = copy.deepcopy([part.state_dict() for part in parts])
    torch.save({'config': config, 'states': shared, 'history': shared_history}, shared_path)

  for attack in attacks:
    done = out / f'{attack}.pth'
    if done.exists() and torch.load(done, map_location='cpu', weights_only=True)['config'] == config:
      print(f'{attack}: already trained, {done} kept', flush=True)
      continue
    for part, state in zip(parts, shared):
      part.load_state_dict(copy.deepcopy(state))
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    history = list(shared_history)
    run_phase(f'3-robust [{attack}]', 5.0, attack, config['epochs'][2], history)
    torch.save({'config': config, 'attack': attack, 'encoder_state': encoder.state_dict(), 'decoder_state': decoder.state_dict()},
               out / f'{attack}.pth')
    (out / f'{attack}_history.json').write_text(json.dumps(history, indent=1) + '\n', encoding='utf-8')


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--train-dir', type=Path, required=True)
  parser.add_argument('--out', type=Path, default=Path('runs/full'))
  parser.add_argument('--attacks', nargs='+', default=['none', 'salt_and_pepper_noise', 'rotation'],
                      choices=['none', *NoiseLayer.ATTACKS])
  parser.add_argument('--dim', type=int, default=64)
  parser.add_argument('--image-size', type=int, default=128, help='a multiple of 32')
  parser.add_argument('--watermark-length', type=int, default=64)
  parser.add_argument('--epochs', type=int, nargs=3, default=[10, 10, 15], metavar=('PHASE1', 'PHASE2', 'PHASE3'))
  parser.add_argument('--batch-size', type=int, default=4)
  parser.add_argument('--lr', type=float, default=2e-4)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--legacy', action='store_true', help='bring back the two bugs of the first version (window shift, 1-D DCT)')
  args = parser.parse_args()

  set_legacy(args.legacy)
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  config = {'dim': args.dim, 'num_stages': 3, 'num_heads': 4, 'window_size': 8, 'watermark_length': args.watermark_length,
            'image_size': args.image_size, 'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr, 'seed': args.seed,
            'legacy': args.legacy}

  paths = list_images(args.train_dir)
  if len(paths) <= VALIDATION_IMAGES:
    raise SystemExit(f'{len(paths)} images in {args.train_dir}: more than {VALIDATION_IMAGES} are needed')
  train_set = CustomDataset(paths[:-VALIDATION_IMAGES], args.image_size, args.watermark_length)
  valid_set = CustomDataset(paths[-VALIDATION_IMAGES:], args.image_size, args.watermark_length, fixed_watermarks=True)
  train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
  valid_loader = DataLoader(valid_set, batch_size=16)

  args.out.mkdir(parents=True, exist_ok=True)
  train_all(args.attacks, config, train_loader, valid_loader, device, args.out)


if __name__ == '__main__':
  main()
