import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

EXTENSIONS = ('.png', '.jpg', '.jpeg')


def list_images(img_dir):
  """Every image of a folder, in a fixed order (os.listdir gives no order, so splits would differ between machines)."""
  paths = sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.lower().endswith(EXTENSIONS))
  if not paths:
    raise FileNotFoundError(f'no {EXTENSIONS} image in {img_dir}')
  return paths


class CustomDataset(Dataset):
  """Images resized to a square, each with a random bit string.

  fixed_watermarks=True gives image i the same bits every time, which validation and testing need to be repeatable.
  The resized images are kept in memory: decoding them again every epoch costs more than the 40 MB they take.
  """

  def __init__(self, img_paths, img_size=128, bit_length=64, fixed_watermarks=False):
    self.img_paths = list_images(img_paths) if isinstance(img_paths, (str, os.PathLike)) else list(img_paths)
    self.bit_length = bit_length
    self.fixed_watermarks = fixed_watermarks
    self.transform = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor()])
    self.cache = {}

  def __len__(self):
    return len(self.img_paths)

  def __getitem__(self, idx):
    if idx not in self.cache:
      with Image.open(self.img_paths[idx]) as image:
        self.cache[idx] = self.transform(image.convert('RGB'))
    generator = torch.Generator().manual_seed(idx) if self.fixed_watermarks else None
    return self.cache[idx], torch.randint(0, 2, (self.bit_length,), generator=generator).float()
