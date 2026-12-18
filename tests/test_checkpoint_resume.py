"""Boundary conditions for the training loop, separate from the course serialization tests."""

import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cs336_basics import checkpoint_layer as ckpt
from cs336_basics.adamw import AdamW
from cs336_basics.checkpointing import load_checkpoint, read_checkpoint, save_checkpoint


@pytest.fixture(autouse=True)
def isolate_randomness():
    py, np_state = random.getstate(), np.random.get_state()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_num_threads(threads)


def pair():
    model = torch.nn.Linear(3, 1)
    return model, AdamW(model.parameters(), lr=1e-3)


def test_rng_and_next_step(tmp_path):
    model, opt = pair()
    random.seed(17)
    np.random.seed(42)
    np.random.randn()  # include the cached Gaussian in the saved generator state
    path = ckpt.save_ckpt(model, opt, 0, tmp_path)

    def draw():
        return random.random(), np.random.randn(), np.random.randint(2**20), torch.rand(6)

    expected = draw()
    new, new_opt = pair()
    assert ckpt.load_ckpt(new, new_opt, path) == 0
    torch.testing.assert_close(draw(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("stored", [2, 3])
def test_legacy_periodic_or_final_from_adamw(stored):
    model, opt = pair()
    for _ in range(3):
        opt.zero_grad()
        model(torch.ones(2, 3)).sum().backward()
        opt.step()
    stream = io.BytesIO()
    save_checkpoint(model, opt, stored, stream)
    stream.seek(0)
    fresh, fresh_opt = pair()
    with pytest.warns(UserWarning, match="no RNG state"):
        assert ckpt.load_ckpt(fresh, fresh_opt, stream) == 3
    stream.seek(0)
    # The course API always round-trips its original counter.
    assert load_checkpoint(stream, fresh, fresh_opt) == stored


def test_legacy_ambiguous_requires_an_explicit_choice(tmp_path):
    model, opt = pair()
    path = tmp_path / "legacy.pt"
    save_checkpoint(model, opt, 8, path)
    with pytest.raises(ValueError, match="Ambiguous"):
        ckpt.load_ckpt(model, opt, path)
    with pytest.warns(UserWarning, match="no RNG state"):
        assert ckpt.load_ckpt(model, opt, path, legacy="periodic") == 9
        assert ckpt.load_ckpt(model, opt, path, legacy="final") == 8


def test_bad_metadata_rejected_before_applying_weights(tmp_path):
    model, opt = pair()
    path = ckpt.save_ckpt(model, opt, 3, tmp_path)
    state = read_checkpoint(path)
    new, new_opt = pair()
    before = new.weight.detach().clone()
    for key, val, message in [("next_step", 4, "Inconsistent"), ("version", 77, "Unsupported")]:
        original = state["training"][key]
        state["training"][key] = val
        torch.save(state, path)
        with pytest.raises(ValueError, match=message):
            ckpt.load_ckpt(new, new_opt, path)
        assert torch.equal(new.weight, before)
        state["training"][key] = original


@pytest.mark.parametrize("failure", ["serialize", "rename"])
def test_failed_save_keeps_previous_file(tmp_path, monkeypatch, failure):
    model, opt = pair()
    path = ckpt.save_ckpt(model, opt, 3, tmp_path)
    before = path.read_bytes()

    def fail(*args, **kwargs):
        if failure == "serialize":
            args[3].write(b"incomplete")
        raise OSError("simulated disk error")

    if failure == "serialize":
        monkeypatch.setattr(ckpt, "save_checkpoint", fail)
    else:
        monkeypatch.setattr(ckpt.os, "replace", fail)
    with pytest.raises(OSError, match="simulated"):
        ckpt.save_ckpt(model, opt, 3, tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


@pytest.mark.parametrize(("total", "interval", "expected"), [(6, 3, [3, 6]), (7, 3, [3, 6, 7]), (5, 0, [5])])
def test_loop_boundaries_and_resume(tmp_path, monkeypatch, total, interval, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cs336_basics"))
    import train_loop

    data = tmp_path / "tokens.npy"
    np.save(data, np.random.default_rng(1).integers(0, 32, 512, dtype=np.uint16))
    recorded = []
    save = train_loop.save_ckpt

    def observe(model, opt, step, folder):
        recorded.append(step)
        return save(model, opt, step, folder)

    monkeypatch.setattr(train_loop, "save_ckpt", observe)
    reference = tmp_path / "ref"

    def run(folder, start=0):
        argv = [
            "train_loop.py",
            "--train_data",
            str(data),
            "--val_data",
            str(data),
            "--device",
            "cpu",
            "--vocab_size",
            "32",
            "--num_layers",
            "1",
            "--num_heads",
            "2",
            "--context_length",
            "8",
            "--batch_size",
            "2",
            "--d_model",
            "16",
            "--d_ff",
            "32",
            "--total_steps",
            str(total),
            "--warmup_steps",
            "2",
            "--save_interval",
            str(interval),
            "--log_interval",
            "1",
            "--eval_interval",
            "2",
            "--eval_batches",
            "1",
            "--checkpoint_dir",
            str(folder),
            "--log_dir",
            str(folder),
        ]
        if start:
            argv.extend(["--resume_from", str(reference / f"ckpt_step_{start}.pt")])
        monkeypatch.setattr(sys, "argv", argv)
        recorded.clear()
        train_loop.main()
        assert recorded == [n for n in expected if n > start]
        path = folder / "exp_default.jsonl"
        if not path.exists():
            return []
        return [
            (r["step"], r["split"], r["lr"], r["loss"], r["val_loss"])
            for r in map(json.loads, path.read_text().splitlines())
        ]

    trace = run(reference)
    assert [x[0] for x in trace if x[1] == "train"] == list(range(total))
    for start in expected:
        folder = tmp_path / str(start)
        assert run(folder, start) == [event for event in trace if event[0] >= start]
        if start < total:
            a, b = (read_checkpoint(d / f"ckpt_step_{total}.pt") for d in (reference, folder))
            for key in ("model_state", "opt_state"):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
