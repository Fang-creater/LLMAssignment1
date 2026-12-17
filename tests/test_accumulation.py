"""Check one real AdamW update at a fixed number of input positions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_accumulation_preserves_update(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cs336_basics"))
    from model_layer import create_model, create_optimizer
    from train_step import train_step

    tokens = np.random.default_rng(18).integers(0, 32, size=1024, dtype=np.uint16)

    def update(batch):
        args = SimpleNamespace(
            batch_size=batch, gradient_accumulation_steps=16 // batch,
            device="cpu", vocab_size=32, context_length=8, num_layers=2,
            d_model=16, num_heads=2, d_ff=32, max_lr=3e-4, min_lr=3e-5,
            warmup_steps=2, total_steps=20, weight_decay=0.01,
            max_grad_norm=1.0, eps=1e-8, betas=(0.9, 0.999),
        )
        torch.manual_seed(42)
        np.random.seed(42)
        model = create_model(args, "cpu")
        optimizer = create_optimizer(model, args)
        # Use the end of warm-up so the learning rate is nonzero.
        result = train_step(2, model, optimizer, tokens, args)
        assert result["lr"] > 0
        return result["loss"], list(model.parameters())

    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            loss, full = update(16)
            for batch in (8, 4):
                split_loss, split = update(batch)
                assert split_loss == pytest.approx(loss, abs=2e-6)
                for p, q in zip(full, split, strict=True):
                    torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=2e-6)
                    torch.testing.assert_close(p, q, rtol=1e-4, atol=2e-6)
    finally:
        np.random.set_state(numpy_state)
