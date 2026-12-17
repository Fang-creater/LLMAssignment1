# Training a 22.7M-parameter Transformer on one GPU

How much GPU memory does one optimizer update really need? I built a decoder-only language model and training pipeline, then compared three ways of processing the same **4,096 token positions per update**.

On an RTX 4060 Laptop GPU, accumulating four microbatches of four sequences used **61% less peak tensor memory** and processed **9–10% more tokens per second** than one batch of sixteen. Both measurement orders gave the same ranking. The speed result is specific to this workload.

[Timing samples](docs/performance/) · [Training loop](cs336_basics/train_step.py) · [Validation logs](#what-the-training-logs-support) · [Reproduce](#reproduce-the-results)

![GPU measurements at fixed batch size. Four microbatches of four reached 27.5 to 28 thousand tokens per second using less than 0.85 GiB.](docs/figures/accumulation.png)

## Keeping the optimization problem fixed

My [initial batch sweep](docs/experiments.md#a-separate-synchronized-systems-benchmark) showed that batch 16 processed more tokens per second than batch 8. It also doubled the number of training examples behind each optimizer update. To compare memory costs fairly, I held the model, sequence length, number of examples and optimizer schedule fixed.

The [training step](cs336_basics/train_step.py) clears gradients once, divides each microbatch loss by the number of microbatches and accumulates gradients. It clips the combined gradient and runs AdamW once. Clipping each microbatch separately would change the update.

| Sequences × accumulation steps | Tokens/update | Tokens/s | Peak allocated | Median update |
| --- | ---: | ---: | ---: | ---: |
| 16 × 1 | 4,096 | 25,203–25,475 | 2,189–2,190 MiB | 160–161 ms |
| 8 × 2 | 4,096 | 25,444–25,536 | 1,322–1,324 MiB | 159–160 ms |
| 4 × 4 | 4,096 | 27,510–27,968 | 855–862 MiB | 146–148 ms |

Each range spans [ascending](docs/performance/fixed_up.json) and [descending](docs/performance/fixed_down.json) microbatch orders. The [benchmark](tools/benchmark_training.py) uses FP32, synthetic token IDs, ten warm-up updates and thirty timed updates per setting. Each measurement ends after CUDA synchronization. Allocation is PyTorch's peak live tensor memory during the timed interval.

**How I checked the comparison.** The largest difference in reported loss at matching timed updates was below 0.000001. A separate [CPU regression test](tests/test_accumulation.py) compares loss, gradients and parameters after one AdamW step on a small model. These checks would catch a missing loss divisor or a misplaced optimizer step. They cannot establish identical long-run convergence.

**How I would use the result.** On this machine I would start with 4 × 4. It kept peak allocation below 1 GiB and had the highest measured throughput. Smaller microbatches reduce the activations that must coexist during backpropagation. The throughput increase needs further investigation. A useful next measurement would separate kernel time from launch and synchronization overhead across more batch shapes.

## Where the parameters and memory go

The model uses a 10,000-token vocabulary, four [pre-normalized blocks](cs336_basics/transformer_block.py), width 512, 16 attention heads and 256-token windows. [RoPE](cs336_basics/multihead_self_attention_rope.py) rotates queries and keys. The SwiGLU hidden width is 1,344.

| Component | Calculation | Parameters |
| --- | --- | ---: |
| Separate embedding and vocabulary projection | 2 × 10,000 × 512 | 10,240,000 |
| Query, key, value and output projections | 4 × 4 × 512² | 4,194,304 |
| Three matrices per SwiGLU layer | 4 × 3 × 512 × 1,344 | 8,257,536 |
| RMSNorm scales | 9 × 512 | 4,608 |
| **Total** | [Constructor](cs336_basics/transformer_lm.py) · [Independent count](tools/compare_runs.py) | **22,696,448** |

The FP32 weights occupy about 87 MiB. Training also needs gradients, optimizer state, intermediate activations and temporary tensors. This explains why the weight count alone is a poor guide to the memory needed for a training run.

The [byte-pair trainer](cs336_basics/train_bpe2.py) indexes which sequences contain each pair. A merge revisits only affected sequences, at the cost of retaining the index and pre-token sequences in memory. Choosing the next pair still scans the pair counts. For training, the [data layer](cs336_basics/data_layer.py) memory-maps token arrays and the [sampler](cs336_basics/data_loading.py) shifts each target window by one position.

## What the training logs support

The TinyStories schedule covers 80,000 updates, or 327.68 million token positions at 16 × 256 per update. The last saved validation at [step 79,000](data/logs/exp_default.jsonl#L870) recorded cross-entropy **1.3844** and perplexity **3.99**. [Validation](cs336_basics/eval_layer.py) samples windows from the validation array. The GPU timing study above is a separate experiment.

![Sampled TinyStories validation loss and the difference between models trained with and without rotary positions.](docs/figures/validation.png)

Three decisions illustrate how I interpret these experiments.

- **Keep the positional encoding comparison.** In the [short runs](data/ablation_nope/), the model with rotary embeddings had lower validation loss at all 24 matching evaluation steps. The gap narrowed from 0.4028 at step 200 to 0.0638 at step 4,800. These are repeated observations of one pair of training runs, so the result still needs replication across seeds.
- **Qualify the feed-forward comparison.** Replacing SwiGLU with SiLU raised loss from 1.6631 to 1.7161 at step 4,800. The hidden width also changed from 1,344 to 2,048. I cannot attribute that difference to gating alone.
- **Withdraw the normalization-order comparison.** The [original constructor](https://github.com/Fang-creater/LLMAssignment1/blob/257b4a0/cs336_basics/transformer_lm.py) left newly initialized blocks in pre-norm mode when the top-level flag changed. The corrected code forwards the flag and [tests](tests/test_training_options.py) check every block. The historical runs cannot answer this question.

The [experiment notes](docs/experiments.md) also cover learning rates, batch size, RMSNorm and separate OpenWebText runs. Perplexities from different corpora or tokenizations answer different questions.

## Reproduce the results

The first three commands use only Python's standard library and the included records. They check logged perplexity, rederive throughput from individual timings and compare the runs at matching evaluation steps.

```bash
python tools/read_logs.py
python tools/check_profile.py
python tools/compare_runs.py
```

Use Linux with Python 3.12 or 3.13 for the tests. The last two commands need CUDA and generate their own input data.

```bash
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked python tools/benchmark_training.py --effective-batch 16 --batches 4 8 16
uv run --locked python tools/benchmark_training.py --effective-batch 16 --batches 16 8 4
```

The [clean checkout](docs/test-accumulation.txt) recorded **51 passed and 1 expected failure**. The assignment marks a tokenizer memory test as an expected failure on Linux. [Earlier run](docs/test-results.txt) · [Component checks](docs/component-tests.txt). The [figure script](tools/plot_evidence.py) uses Matplotlib. Raw corpora, token arrays and training checkpoints stay outside the repository.

## Project context

I implemented the tokenizer, model components, optimizer and training experiments as an independent study of [Stanford CS336](https://cs336.stanford.edu/), using PyTorch tensor operations and selected library layers. The [assignment](https://github.com/stanford-cs336/assignment1-basics) provides starter materials, fixtures and the original tests. The later benchmarks, analysis scripts, regression tests, SiLU adapter repair, normalization flag fix and documentation used AI assistance. See [LICENSE](LICENSE).
