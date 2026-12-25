import pytest
import torch

from models.blocks.decoder import Decoder
from models.blocks.encoder import Encoder
from models.blocks.noise_layer import NoiseLayer
from models.components.FETB import FrequencyEnhancedBlock
from models.components.layers.swin_transformer import SwinTransformer, window_partition, window_reverse
from train import evaluate
from utils.metrics import PSNR, bit_accuracy


def test_window_partition_is_undone_by_window_reverse():
  x = torch.rand(2, 5, 16, 24)
  assert torch.equal(window_reverse(window_partition(x, 8), 8, 16, 24), x)


@pytest.mark.parametrize('legacy, aligned', [(False, True), (True, False)])
def test_shifted_windows_come_back_to_their_place(monkeypatch, legacy, aligned):
  """With attention replaced by the identity, a shifted block must return norm(x) + x at the same pixels."""
  monkeypatch.setattr(SwinTransformer, 'legacy_shift', legacy)
  block = SwinTransformer(8, num_heads=2, window_size=8, shift_size=4)
  block.wmha = torch.nn.Identity()
  block.ffn = torch.nn.Sequential(torch.nn.Identity())
  block.norm1 = block.norm2 = torch.nn.Identity()
  x = torch.rand(1, 8, 16, 16)
  assert torch.allclose(block(x), 4 * x) is aligned  # (x + x) + (x + x)


def test_frequency_block_uses_a_two_dimensional_dct():
  """A constant 4x4 patch has only the DC coefficient, 4 x value; vertical stripes have the same energy along one axis only."""
  block = FrequencyEnhancedBlock(4)
  seen = []
  block.fc = torch.nn.Sequential(torch.nn.Identity())
  block.fc.register_forward_hook(lambda module, inputs, output: seen.append(output.detach()))
  stripes = torch.tensor([1.0, -1.0, 1.0, -1.0]).expand(1, 4, 4, 4)
  block(stripes)
  block(stripes.transpose(2, 3))  # a 2-D DCT treats rows and columns alike, the 1-D DCT of the flattened patch does not
  assert torch.allclose(seen[0], seen[1], atol=1e-5)


def test_shapes_and_gradients():
  encoder, decoder = Encoder(dim=8), Decoder(dim=8)
  image, bits = torch.rand(2, 3, 32, 32), torch.randint(0, 2, (2, 64)).float()
  marked = encoder(image, bits)
  logits = decoder(marked)
  assert marked.shape == image.shape and logits.shape == bits.shape
  logits.sum().backward()
  assert all(p.grad is not None for p in encoder.watermark_encoder.parameters())


@pytest.mark.parametrize('attack', NoiseLayer.ATTACKS)
def test_attacks_keep_shape_and_range_and_pass_gradients(attack):
  image = torch.rand(2, 3, 32, 32, requires_grad=True)
  attacked = NoiseLayer()(image, attack_type=attack)
  assert attacked.shape == image.shape
  assert attacked.min() >= -1e-5 and attacked.max() <= 1 + 1e-5
  assert not torch.equal(attacked, image)
  attacked.sum().backward()
  assert image.grad.abs().sum() > 0


def test_unknown_attack_is_an_error():
  with pytest.raises(ValueError):
    NoiseLayer()(torch.rand(1, 3, 8, 8), attack_type='typo')


def test_metrics():
  assert PSNR(torch.zeros(1, 3, 4, 4), torch.full((1, 3, 4, 4), 0.1)) == pytest.approx(20.0, abs=1e-3)
  assert bit_accuracy(torch.tensor([[1.0, 0.0, 1.0, 0.0]]), torch.tensor([[2.0, -1.0, -3.0, 4.0]])) == 50.0


def test_evaluation_is_repeatable():
  encoder, decoder = Encoder(dim=8), Decoder(dim=8)
  data = [(torch.rand(2, 3, 32, 32), torch.randint(0, 2, (2, 64)).float())]
  runs = [evaluate(encoder, decoder, NoiseLayer(), data, torch.device('cpu'), 'rotation') for _ in range(2)]
  assert runs[0] == runs[1]
