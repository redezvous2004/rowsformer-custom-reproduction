import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import random
import kornia

class NoiseLayer(nn.Module):
  ATTACKS = ('gaussian_noise', 'salt_and_pepper_noise', 'gaussian_blur', 'median_blur', 'cropout', 'dropout', 'rotation', 'scaling')

  def __init__(self, attack_types=None):
    super().__init__()
    self.attack_types = attack_types or ['none', *self.ATTACKS]

  def seed(self, seed):
    """Make the attacks that use Python's `random` repeatable; returns the state to give back to `restore`."""
    state = random.getstate()
    random.seed(seed)
    return state

  def restore(self, state):
    random.setstate(state)

  def set_attack_types(self, attack_types):
    self.attack_types = attack_types
  def gaussian_noise(self, x, sigma=None):
    '''
      Training phase: 0.001 -> 0.04
      Test phase: 0.01 -> 0.05
    '''
    if sigma is None:
      sigma = torch.rand(1).item() * 0.039 + 0.001

    noise = torch.randn_like(x) * sigma

    attacked_img = x + noise
    return torch.clamp(attacked_img, 0, 1)

  def salt_and_pepper_noise(self, x, ratio=None):
    '''
      Training phase: 0.001 -> 0.04
      Test phase: 0.01 -> 0.05
    '''
    if ratio is None:
      ratio = torch.rand(1).item() * 0.039 + 0.001

    batch, channels, height, width = x.shape
    attacked_img = x.clone()

    probs = torch.rand((batch, 1, height, width), device=x.device)
    attacked_img = torch.where(probs < (ratio / 2.0), torch.tensor(1.0, device=x.device), attacked_img)
    attacked_img = torch.where(probs > (1.0 - ratio / 2.0), torch.tensor(0.0, device=x.device), attacked_img)
    return attacked_img

  def gaussian_blur(self, x, sigma=2.0, kernel_size=5):
    '''
        Fixed 2 in training phase
        0.0001 -> 2 in testing phase
    '''
    attacked_img = TF.gaussian_blur(x, [kernel_size, kernel_size], [sigma, sigma])
    return attacked_img

  def median_blur(self, x, kernel_size=7):
    '''
       Fixed window: 7x7 in training phase
       3x3, 5x5, 7x7 window in testing phase
    '''
    pad = kernel_size // 2
    x_padded = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    batch, channels, height, width = x.shape
    patches = F.unfold(x_padded, kernel_size=kernel_size) # (batch, channels * Kh * Kw, L)

    patches = patches.view(batch, channels, kernel_size * kernel_size, height, width)

    attacked_img, _ = torch.median(patches, dim=2)

    return attacked_img

  def cropout(self, x, ratio=0.4):
    '''
      Ratio 0.4 during training phase
      Ratio [0.1, 0.5] during testing phase
    FIX: was replacing cropped region with original_img — leaks original image!
      Now fills with mean fill value (neutral) to avoid leaking cover image.
    '''
    batch, channels, height, width = x.shape
    crop_h = int(height * ratio ** 0.5)
    crop_w = int(width * ratio ** 0.5)

    random_top = torch.randint(0, height - crop_h + 1, (1,)).item()
    random_left = torch.randint(0, width - crop_w + 1, (1,)).item()

    fill_value = x.mean(dim=(2, 3), keepdim=True)  # (batch, channels, 1, 1)
    fill = fill_value.expand(-1, -1, crop_h, crop_w)  # (batch, channels, crop_h, crop_w)

    x = x.clone()
    x[:, :, random_top:random_top + crop_h, random_left:random_left + crop_w] = fill
    return x

  def dropout(self, x, ratio=0.4):
    '''
      Ratio 0.4 during training phase
      Ratio [0.2, 0.6] during testing phase
    FIX: was leaking original image into dropped pixels — bad for blind extraction.
      Now replaced with mean fill to avoid leaking cover signal.
    '''
    mask = (torch.rand_like(x) > ratio).float()
    fill_value = x.mean(dim=(2, 3), keepdim=True)
    fill = fill_value.expand_as(x)
    return x * mask + fill * (1 - mask)

  def rotation(self, x, angle=None):
    '''
      Angle range: [-30, 30] for both phase
    '''
    if angle is None:
      angle = random.uniform(-30.0, 30.0)

    angle_tensor = torch.tensor([angle] * x.shape[0], device=x.device)

    attacked_img = kornia.geometry.transform.rotate(x, angle_tensor)
    return attacked_img

  def scaling(self, x, ratio=None):
    '''
      Ratio [0.7, 1.5] during training phase
      Ratio [0.6, 2] during testing phase
    '''
    if ratio is None:
      ratio = torch.rand(1).item() * 0.8 + 0.7

    batch, channels, height, width = x.shape

    new_h = int(height * ratio)
    new_w = int(width * ratio)


    scaled_img = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)

    attacked_img = F.interpolate(scaled_img, size=(height, width), mode='bilinear', align_corners=False)

    return attacked_img

  def forward(self, x, attack_type=None, strength=None):
    """Apply one attack. `strength` overrides the random training strength (sigma, ratio, kernel size, angle or scale)."""
    if attack_type is None:
      attack_type = random.choice(self.attack_types)
    if attack_type == 'none':
      return x
    if attack_type not in self.ATTACKS:
      raise ValueError(f'unknown attack {attack_type!r}, expected one of {("none", *self.ATTACKS)}')
    attack = getattr(self, attack_type)
    return attack(x) if strength is None else attack(x, strength)
