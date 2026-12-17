# Training a Transformer on a single GPU

A 22.7M-parameter decoder-only language model built as an independent study of [Stanford CS336](https://cs336.stanford.edu/). The project follows a token from byte-level BPE through a memory-mapped input pipeline, causal attention and an AdamW update. Two experiments ask how well the model predicts text and how efficiently the training loop uses a laptop GPU.

[Experiment notes](docs/experiments.md) · [Model](cs336_basics/transformer_lm.py) · [Training loop](cs336_basics/train_loop.py) · [Test record](docs/test-results.txt)

## How much throughput does a larger batch buy?

On an RTX 4060 Laptop GPU, doubling the batch from 8 to 16 improved throughput by **9–12%** across two runs and increased peak allocated memory by **77%**. Batch 8 retained about 89–92% of the throughput at roughly 56% of the memory cost.

| Sequences per step | Training tokens/s, two runs | Peak GPU allocation |
| ---: | ---: | ---: |
| 1 | 6,029–7,480 | 478–480 MiB |
| 4 | 17,011–21,163 | 762–767 MiB |
| 8 | 22,551–23,365 | 1,235 MiB |
| 16 | 25,237–25,381 | 2,187–2,190 MiB |

The [benchmark](tools/benchmark_training.py) times complete training updates with 256-token windows and synthetic IDs. It synchronizes CUDA after each step and repeats the experiment in reverse batch order. The [raw timings](docs/performance/) include a separate input-pipeline measurement.

## What did the model learn?

The 80,000-step TinyStories schedule covers 327.68 million token positions. The last logged validation at [step 79,000](data/logs/exp_default.jsonl#L870) recorded a cross-entropy of **1.3844** and perplexity of **3.99**. Validation uses sampled windows.

![TinyStories training and validation loss](data/logs/plots/loss_vs_steps.png)

In a shorter comparison, removing RoPE raised validation loss from 1.6631 to 1.7269. The [experiment notes](docs/experiments.md) also cover learning rates, batch size, feed-forward layers, the separate OpenWebText runs and a withdrawn normalization comparison.

## Verify the results

The first two commands use only Python's standard library and the included records. The remaining commands use the locked environment with Python 3.12 or 3.13.

```bash
python tools/read_logs.py
python tools/check_profile.py
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked python tools/benchmark_training.py --device cpu --batches 1 --warmup 1 --steps 2
```

The [clean-checkout run](docs/test-results.txt) recorded **50 passed and 1 expected failure**. The course marks a one-megabyte tokenizer memory test as expected to fail on Linux. It unexpectedly passed in an [earlier component run](docs/component-tests.txt). Three new tests cover normalization order and gate gradients.

## Scope

The starter materials, fixtures and original tests come from [CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics). The implementation uses PyTorch tensor operations and selected library layers. The training experiments are independent reproductions. The later benchmark, verification scripts, SiLU adapter repair, normalization flag fix and documentation were developed with AI assistance. See [LICENSE](LICENSE).
