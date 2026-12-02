"""NWD similarity for paired boxes."""

import torch

from edge_brain.training.nwd import NWD_CONSTANT, nwd_similarity


def test_identical_boxes_have_similarity_one() -> None:
    box = torch.tensor([[0.0, 0.0, 10.0, 4.0]])
    value = nwd_similarity(box, box, NWD_CONSTANT)
    assert torch.allclose(value, torch.ones_like(value))


def test_center_shift_equal_to_the_constant() -> None:
    box = torch.tensor([[0.0, 0.0, 8.0, 6.0]])
    shifted = box.clone()
    shifted[:, 0] += NWD_CONSTANT
    shifted[:, 2] += NWD_CONSTANT
    value = nwd_similarity(box, shifted, NWD_CONSTANT)
    expected = torch.full_like(value, torch.exp(torch.tensor(-1.0)))
    assert torch.allclose(value, expected, atol=1e-6)
