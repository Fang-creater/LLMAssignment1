"""Regression checks added after the original training runs."""

import pytest
import torch

from cs336_basics.positionwise_feedforward import silu
from cs336_basics.transformer_lm import TransformerLM


@pytest.mark.parametrize("pre_norm", [True, False])
def test_fresh_model_propagates_norm_order(pre_norm):
    model = TransformerLM(vocab_size=32, context_length=8, d_model=16, num_heads=2,
                          d_ff=32, num_layers=2, use_prenorm=pre_norm)
    assert all(layer.use_prenorm == pre_norm for layer in model.layers)
    output = model(torch.arange(8).reshape(1, 8))
    assert output.shape == (1, 8, 32)
    assert torch.isfinite(output).all()


def test_gate_gradient_on_signed_inputs():
    x = torch.linspace(-12, 12, 17, dtype=torch.float64, requires_grad=True)
    y = silu(x)
    reference = torch.nn.functional.silu(x)
    torch.testing.assert_close(y, reference)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.autograd.grad(reference.sum(), x)[0])
