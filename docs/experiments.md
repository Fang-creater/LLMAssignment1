# Training and measurement notes

[Project overview](../README.md) · [Training loop](../cs336_basics/train_loop.py) · [Log reader](../tools/read_logs.py) · [Checkpoint recovery study](checkpoint_recovery.md)

## What is in the archive

Each JSONL line records a training sample or a validation event. Run `python tools/read_logs.py` from the repository root to check perplexity against exp(loss) and show each run separately. A step counter or elapsed-time reset starts a new segment. The median rate uses logged training samples after step zero. GPU work in the historical training code may be asynchronous, so use the synchronized benchmark below for timing comparisons.

| Corpus | Vocabulary | Scheduled updates | Last train sample | Last validation | Loss | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [TinyStories V2-GPT4](../data/logs/exp_default.jsonl#L870) | 10,000 | 80,000 | 79,900 | 79,000 | 1.3844 | 3.99 |
| [OpenWebText baseline](../data/logs_owt/exp_default.jsonl#L870) | 10,000 | 80,000 | 79,900 | 79,000 | 3.7803 | 43.83 |

[Validation](../cs336_basics/eval_layer.py) samples random contiguous windows from the validation array. Each position predicts the next token. The reported perplexities reflect these sampled batches. Corpus and vocabulary affect perplexity, so a comparison across rows has limited meaning.

A separate OpenWebText experiment used a 32,000-token vocabulary, width 256, 8 heads, and 512-token windows. The recorded configuration implies 51.2M training tokens (50,000 × 2 × 512). The original notes estimated 220 minutes. There is no matching log in this archive and no reported validation score for that experiment.

## What changed in the short runs

The TinyStories comparisons below use the last saved evaluation at step 4,800 of a 5,000-step schedule. Each row compares individual runs. A repeated baseline across experiment folders does not give independent replication.

| Change | Validation loss | Interpretation |
| --- | --- | --- |
| [RoPE → no positional encoding](../data/ablation_nope/) | 1.6631 → 1.7269 | Removing the rotation increased loss by 0.0638 in this run. |
| [SwiGLU → SiLU FFN](../data/ablation_swiglu/) | 1.6631 → 1.7161 | The gate and hidden width both change (1,344 → 2,048). |
| [RMSNorm → no RMSNorm](../data/ablation_rmsnorm/) | 1.6631 → 1.6395 | Both at peak LR 0.0008. The 2.1861 result used a different LR, 0.0001. |
| [Peak LR 0.001 → 0.003](../data/lr_sweep/) | 1.6437 → 1.6444 | The gap is too small to rank settings confidently from one seed. |

The [batch sweep](../data/batch_sweep/) varies both learning rate and tokens per update. At a fixed step count, batch 64 processes four times as many tokens as batch 16. Its lower validation loss cannot be attributed solely to batch size.

**Withdrawn comparison.** In the [old model constructor](https://github.com/Fang-creater/LLMAssignment1/blob/257b4a0/cs336_basics/transformer_lm.py), fresh blocks kept the pre-norm default even when the top-level flag changed. The archived pre/post-norm logs therefore do not establish an effect of normalization order. The constructor now forwards the flag and [regression tests](../tests/test_training_options.py) check every block. The original training runs have not been repeated.

![RoPE and NoPE training and validation curves](../data/ablation_nope/rope_vs_nope_curves.png)

## A separate, synchronized systems benchmark

The [benchmark](../tools/benchmark_training.py) drives the project's actual optimizer and training step with random token IDs in a temporary 4 MiB uint16 memory map. It initializes a fresh model and optimizer for each batch size, warms up for 10 updates and measures 30 updates. Each step includes sampling, copies, forward pass, loss, backward pass, clipping and optimizer update. Timing ends after CUDA synchronization. Validation, logging and checkpoint writes are outside the timed region.

Each cell with a pair lists [ascending](performance/ascending.json) / [descending](performance/descending.json) batch order. Both runs used PyTorch 2.11.0+cu130, FP32, Python 3.13.16, WSL2 and an RTX 4060 Laptop GPU. Other local tests were running during measurement.

| Batch | Tokens/s | Median step (ms) | Median input (ms) | Peak allocated (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6,029 / 7,480 | 41.817 / 33.876 | 0.276 / 0.108 | 480 / 478 |
| 4 | 17,011 / 21,163 | 58.282 / 48.176 | 0.175 / 0.129 | 767 / 762 |
| 8 | 22,551 / 23,365 | 89.892 / 87.534 | 0.316 / 0.136 | 1,235 / 1,235 |
| 16 | 25,237 / 25,381 | 161.757 / 160.366 | 0.174 / 0.224 | 2,187 / 2,190 |

Throughput divides total tokens by total timed seconds. Peak memory uses PyTorch's allocated tensor memory, excluding unused cache and other processes. Input timing samples the same windows separately with device transfer and synchronization. This warm, small working set says little about cold storage or a multi-gigabyte corpus. The two orders expose run-to-run variability. They do not provide confidence intervals.

![Throughput and allocation as the batch size changes](figures/gpu.png)

## Fixed work per optimizer update

A second experiment keeps the 16 sequences per update fixed. Each sequence has 256 positions. The [ascending run](performance/fixed_up.json) and [descending run](performance/fixed_down.json) use the same hardware, model shape, FP32 arithmetic, synthetic data generator, warm-up length and timed update count as the first sweep. Each setting starts with seed 42. Rows show ascending / descending measurements, paired within each run.

| Microbatch × passes | Tokens/s | Median update (ms) | Median input (ms) | Peak allocated (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 4 × 4 | 27,968 / 27,510 | 145.854 / 147.662 | 0.488 / 0.454 | 862 / 855 |
| 8 × 2 | 25,536 / 25,444 | 159.411 / 160.027 | 0.299 / 0.303 | 1,322 / 1,324 |
| 16 × 1 | 25,475 / 25,203 | 160.108 / 161.462 | 0.266 / 0.173 | 2,189 / 2,190 |

For each setting, the numerator for throughput is 30 × 16 × 256 = 122,880 positions. The denominator is the sum of the synchronized update durations. The input column times enough microbatches for a full update in a separate pass. It cannot be subtracted from elapsed time to isolate GPU compute.

Relative to 16 × 1, the 4 × 4 configuration changed throughput by +9.79% / +9.15% and peak tensor allocation by −60.61% / −60.98%. The direction held when the run order was reversed. There were two measurement sessions on one laptop, with no controls on clock frequency or background work. The timings do not identify the kernel or hardware mechanism responsible.

The [training step](../cs336_basics/train_step.py) reads a scalar loss back to the host on each microbatch. This synchronization is included in the measurements. [Profile checks](../tools/check_profile.py) validate the sample counts, finite loss values, medians and work per update. The largest absolute difference in tracked loss against the corresponding 16 × 1 update was 9.54 × 10⁻⁷ in both orders. These short runs on synthetic IDs measure execution cost. The TinyStories quality metrics come from the original training logs.

To reproduce these measurements and rebuild the figures, run the following commands after environment setup. Plotting needs only the saved records and Matplotlib.

```bash
uv run --locked python tools/benchmark_training.py --effective-batch 16 --batches 4 8 16
uv run --locked python tools/benchmark_training.py --effective-batch 16 --batches 16 8 4
uv run --locked --with matplotlib python tools/plot_evidence.py
```

## Recovery after interruption

The [checkpoint study](checkpoint_recovery.md) tests the next update after a restart, including the sampler state consumed by validation. A separate 36-run experiment measures file writes, loading and repeated updates at fixed final state. That study uses a 2.96M-parameter model and the TinyStories fixture. The synthetic GPU throughput comparison above uses the 22.7M-parameter model.

## Running the experiments

Run these commands from the repository root in Linux or WSL. The benchmark needs no dataset.

```bash
uv sync --locked
uv run --locked python tools/benchmark_training.py
uv run --locked python tools/benchmark_training.py --batches 16 8 4 1
```

For a full run, supply separate one-dimensional `uint16` NumPy arrays with IDs in the same 10,000-token vocabulary. Use a fresh output directory for each run. Full corpora, token arrays, checkpoints and pickle files stay local. Tokenizer exports and experiment logs are included. The optional tokenizer export scripts also require the `tokenizers` package.

```bash
PYTHONPATH=. uv run --locked python cs336_basics/train_loop.py \
  --train_data data/ts_train_tokens_uint16.npy --val_data data/ts_valid_tokens_uint16.npy \
  --checkpoint_dir runs/ts/checkpoints --log_dir runs/ts/logs --experiment_name tiny \
  --vocab_size 10000 --d_model 512 --num_layers 4 --num_heads 16 --d_ff 1344 \
  --context_length 256 --batch_size 16 --total_steps 80000 --device cuda:0
```

The definition of SiLU is now shared between the feed-forward network and the test adapter. Historical runs used the PyTorch functional gate. The new benchmark uses the explicit gate. Numerical results from new training runs can differ.
