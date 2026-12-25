import copy

import torch
import torch.nn as nn
from tqdm import tqdm

from utils.metrics import PSNR, bit_accuracy


def train_epoch(encoder, decoder, noise_layer, dataloader, criterion, optimizer, device, attack_type=None):
  encoder.train()
  decoder.train()
  parameters = [*encoder.parameters(), *decoder.parameters()]
  total = 0.0

  for images, watermarks in tqdm(dataloader, leave=False, disable=None):
    images, watermarks = images.to(device), watermarks.to(device)

    optimizer.zero_grad()
    watermarked = encoder(images, watermarks)
    extracted = decoder(noise_layer(watermarked, attack_type=attack_type))
    loss, loss_dict = criterion(images, watermarked, watermarks, extracted)
    loss.backward()
    nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
    optimizer.step()
    total += loss_dict['total']

  return total / len(dataloader)


@torch.no_grad()
def evaluate(encoder, decoder, noise_layer, dataloader, device, attack_type='none', strength=None, seed=0):
  """Mean PSNR of the watermarked images and bit accuracy after the attack, over a whole dataset.

  The attack is random, so the generators are seeded here: two models, or two epochs, meet exactly the same attacks.
  """
  encoder.eval()
  decoder.eval()
  python_state = noise_layer.seed(seed)
  try:
    with torch.random.fork_rng():
      torch.manual_seed(seed)
      psnr = accuracy = count = 0
      for images, watermarks in dataloader:
        images, watermarks = images.to(device), watermarks.to(device)
        watermarked = encoder(images, watermarks)
        extracted = decoder(noise_layer(watermarked, attack_type=attack_type, strength=strength))
        psnr += PSNR(images, watermarked) * len(images)
        accuracy += bit_accuracy(watermarks, extracted) * len(images)
        count += len(images)
  finally:
    noise_layer.restore(python_state)
  return psnr / count, accuracy / count


def train(encoder, decoder, noise_layer, train_loader, valid_loader, criterion, optimizer, scheduler, device,
          num_epochs=10, attack_type=None, history=None, phase=''):
  """Train one phase and leave the weights of its best epoch in the models.

  Best = highest bit accuracy on the *validation* images, then highest PSNR (accuracy saturates at 100%).
  """
  best_score, best_state = None, None
  for epoch in range(num_epochs):
    loss = train_epoch(encoder, decoder, noise_layer, train_loader, criterion, optimizer, device, attack_type)
    scheduler.step()
    psnr, accuracy = evaluate(encoder, decoder, noise_layer, valid_loader, device, attack_type or 'none')
    print(f'{phase} epoch {epoch + 1:2d}/{num_epochs}  loss {loss:.4f}  val bit accuracy {accuracy:6.2f}%  val PSNR {psnr:5.2f} dB',
          flush=True)
    if history is not None:
      history.append({'phase': phase, 'epoch': epoch + 1, 'loss': loss, 'val_accuracy': accuracy, 'val_psnr': psnr})

    score = (round(accuracy, 2), psnr)
    if best_score is None or score > best_score:
      best_score = score
      best_state = copy.deepcopy((encoder.state_dict(), decoder.state_dict()))

  encoder.load_state_dict(best_state[0])
  decoder.load_state_dict(best_state[1])
  return best_score
