import torch


def PSNR(img1, img2):
  """Mean PSNR in dB over a batch of images in [0, 1]. Averaged per image: one MSE for the whole batch would hide a bad image."""
  mse = (img1 - img2).pow(2).flatten(1).mean(dim=1).clamp(min=1e-10)
  return (-10 * torch.log10(mse)).mean().item()


def bit_accuracy(origin_wm, extracted_logits):
  """Percentage of watermark bits recovered. 50 is what guessing gives."""
  return ((extracted_logits > 0).float() == origin_wm).float().mean().item() * 100
