# Transformer Language Modelling on a Single GPU

**Independent study of Stanford CS336 · Assignment 1, Spring 2026**

I implemented a byte-level tokenizer, a decoder-only Transformer and an AdamW training pipeline in PyTorch. I trained the model on TinyStories and OpenWebText, compared architectural variants and measured GPU memory and throughput at a fixed token budget. My TinyStories run reached a validation cross-entropy of **1.3844** at the last recorded evaluation, below the [assignment target](cs336_assignment1_basics.pdf#page=40) of 1.45.

In a [follow-up study of checkpoint recovery](docs/checkpoint_recovery.md), I examined the cost of losing work during training. Across **36 timed runs**, four checkpoint intervals reached identical model and optimizer states. The timing of interruptions determined how much work each policy had to repeat.

![TinyStories validation cross-entropy across 79 evaluations, with detail of the final 50,000 steps.](docs/figures/convergence.png)

*Figure 1. Validation loss for the 22.7M-parameter model. The first observation below 1.45 occurred at [step 33,000](data/logs/exp_default.jsonl#L364). Loss subsequently crossed the threshold several times. All 26 observations from step 54,000 to [step 79,000](data/logs/exp_default.jsonl#L870) remained below it.*

[Assignment specification](cs336_assignment1_basics.pdf) · [Model](cs336_basics/transformer_lm.py) · [Experimental record](docs/experiments.md) · [GPU measurements](#4-gpu-memory-and-throughput) · [Checkpoint study](#5-checkpoint-recovery-and-the-cost-of-interruptions) · [Tests](docs/test-checkpoint.txt)

## 1. Implementation and resource accounting

I kept the numerical components separate from the training loop so that I could test individual operations and replace them in subsequent experiments.

| Component | Implementation | Design |
| --- | --- | --- |
| Byte-level BPE | [Trainer](cs336_basics/train_bpe2.py) · [Tokenizer](cs336_basics/tokenizer.py) | An inverted index limits merge updates to affected sequences. Retaining the index costs memory, and each merge still requires a search over pair counts. |
| Input pipeline | [Storage](cs336_basics/data_layer.py) · [Sampler](cs336_basics/data_loading.py) | Memory-mapped token arrays support random windows without loading the full corpus. Targets are shifted by one position. |
| Decoder | [Block](cs336_basics/transformer_block.py) · [Attention](cs336_basics/multihead_self_attention_rope.py) · [Feed-forward layer](cs336_basics/positionwise_feedforward.py) | Pre-normalization, rotary query and key embeddings, residual connections and a gated feed-forward layer. |
| Optimization | [Cross-entropy](cs336_basics/cross_entropy.py) · [AdamW](cs336_basics/adamw.py) · [Schedule](cs336_basics/learning_rate_schedule.py) | Warm-up and cosine decay with gradient clipping before the optimizer update. |
| Training and inference | [Training loop](cs336_basics/train_loop.py) · [Checkpoints](cs336_basics/checkpoint_layer.py) · [Decoding](cs336_basics/decoding.py) | Periodic validation, checkpoint recovery, temperature scaling and nucleus sampling. |

The model has four blocks, width 512, 16 attention heads, a feed-forward width of 1,344 and a context of 256 tokens. Its input embedding and output projection use separate weights. Together these matrices account for **45.1% of the parameters**.

| Parameter group | Calculation | Count |
| --- | --- | ---: |
| Token embedding and output projection | 2 × 10,000 × 512 | 10,240,000 |
| Attention projections | 4 × 4 × 512² | 4,194,304 |
| SwiGLU projections | 4 × 3 × 512 × 1,344 | 8,257,536 |
| RMSNorm scales | 9 × 512 | 4,608 |
| **Total** | [Analytical count and runtime comparison](tools/compare_runs.py) | **22,696,448** |

The FP32 weights occupy about 87 MiB. The larger allocation measured during training includes gradients, optimizer state, intermediate activations and temporary tensors. Section 4 isolates the effect of changing how many sequences are processed simultaneously.

## 2. Training on TinyStories and OpenWebText

I recorded training and validation loss against both optimizer updates and elapsed time. The TinyStories schedule comprises 80,000 updates of 16 sequences × 256 positions, equivalent to 327.68 million scheduled token positions. I report the last saved validation for each run to avoid selecting a favourable fluctuation in sampled loss.

| Training corpus | Vocabulary | Last evaluation | Validation loss | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| [TinyStories V2-GPT4](data/logs/exp_default.jsonl#L870) | 10,000 | 79,000 | 1.3844 | 3.99 |
| [OpenWebText baseline](data/logs_owt/exp_default.jsonl#L870) | 10,000 | 79,000 | 3.7803 | 43.83 |

| TinyStories | OpenWebText |
| :---: | :---: |
| [![TinyStories loss by step](data/logs/plots/loss_vs_steps.png)](data/logs/plots/loss_vs_steps.png) | [![OpenWebText loss by step](data/logs_owt/plots/loss_vs_steps.png)](data/logs_owt/plots/loss_vs_steps.png) |
| [![TinyStories loss by elapsed time](data/logs/plots/loss_vs_time.png)](data/logs/plots/loss_vs_time.png) | [![OpenWebText loss by elapsed time](data/logs_owt/plots/loss_vs_time.png)](data/logs_owt/plots/loss_vs_time.png) |

*Figure 2. Original training records. The upper panels use optimizer steps and the lower panels use elapsed time. Each validation point represents [sampled windows](cs336_basics/eval_layer.py).*

OpenWebText contains more heterogeneous prose than TinyStories. A vocabulary of the same size can also segment the two corpora differently. The per-token loss gap therefore reflects both the prediction task and the tokenization. It cannot isolate a difference in model quality. A separate 32,000-token OpenWebText experiment lacks a matching validation log and is excluded from the table.

## 3. Hyperparameter and architectural experiments

### Learning rate and batch size

I compared six peak learning rates and five batch sizes over shorter schedules. At step 4,800, the validation losses for peak rates of 0.001 and 0.003 were 1.6437 and 1.6444. A difference of 0.0007 in single runs is insufficient to rank the two settings reliably.

[![Training and validation loss for six peak learning rates](data/lr_sweep/lr_sweep_curves.png)](data/lr_sweep/lr_sweep_curves.png)

*Figure 3. [Learning-rate sweep](data/lr_sweep/). The largest tested rate still produced a finite recorded endpoint, so these runs do not locate the divergence boundary.*

[![Training and validation loss for five batch sizes](data/batch_sweep/batch_sweep_curves.png)](data/batch_sweep/batch_sweep_curves.png)

*Figure 4. [Batch-size sweep](data/batch_sweep/). Batch 64 processed four times as many tokens as batch 16 at a given update count. The learning rates also differed. I therefore used a separate fixed-work experiment to compare computational efficiency.*

### Positional information, normalization and gating

| Change from the baseline | Loss at step 4,800 | Interpretation |
| --- | ---: | --- |
| [Remove RoPE](data/ablation_nope/) | 1.6631 → 1.7269 | Higher loss at all 24 matched evaluation steps. |
| [Remove RMSNorm](data/ablation_rmsnorm/) | 1.6631 → 1.6395 | Lower loss in this short run at the same peak rate of 0.0008. Longer training stability remains untested. |
| [Replace SwiGLU with SiLU](data/ablation_swiglu/) | 1.6631 → 1.7161 | The hidden width also changed from 1,344 to 2,048, limiting attribution to the gate alone. |

[![RoPE and NoPE training curves](data/ablation_nope/rope_vs_nope_curves.png)](data/ablation_nope/rope_vs_nope_curves.png)

*Figure 5. Rotary embeddings and the corresponding model without explicit position embeddings. The loss gap declined from 0.4028 at step 200 to 0.0638 at step 4,800. The [paired trajectory](docs/figures/validation.png) describes a single pair of runs. Successive observations share training history.*

| RMSNorm and learning rate | SwiGLU and SiLU feed-forward networks |
| :---: | :---: |
| [![RMSNorm comparison](data/ablation_rmsnorm/rmsnorm_ablation_curves.png)](data/ablation_rmsnorm/rmsnorm_ablation_curves.png) | [![SwiGLU and SiLU comparison](data/ablation_swiglu/swiglu_vs_ffnsilu_curves.png)](data/ablation_swiglu/swiglu_vs_ffnsilu_curves.png) |

*Figure 6. Additional architectural comparisons. The normalization experiment includes several learning rates. Only the matched-rate pair enters the table.*

**Normalization order.** I excluded the original pre-norm versus post-norm comparison from the results. The [earlier constructor](https://github.com/Fang-creater/LLMAssignment1/blob/257b4a0/cs336_basics/transformer_lm.py) retained the pre-norm default inside freshly initialized blocks. The implementation now forwards the flag and a [regression test](tests/test_training_options.py) checks every block. The [original curves](data/ablation_prenorm/prenorm_vs_postnorm_curves.png) remain archived for provenance.

## 4. GPU memory and throughput

The [initial batch sweep](docs/experiments.md#a-separate-synchronized-systems-benchmark) showed a throughput gain of 9–12% from batch 8 to 16 at the cost of 77% higher peak allocation. To isolate the effect of simultaneous execution, I fixed each optimizer update at 16 sequences of 256 tokens. The [training step](cs336_basics/train_step.py) averages the microbatch losses through gradient accumulation, clips the combined gradient and performs one AdamW update.

![Throughput and peak allocated GPU memory for three microbatch sizes with 4,096 positions per update.](docs/figures/accumulation.png)

*Figure 7. FP32 training on an RTX 4060 Laptop GPU. Each setting uses 10 warm-up and 30 timed updates, with CUDA synchronization after each update. Bars show [ascending](docs/performance/fixed_up.json) and [descending](docs/performance/fixed_down.json) microbatch orders.*

| Microbatch × passes | Tokens per second | Peak allocation | Median update |
| --- | ---: | ---: | ---: |
| 16 × 1 | 25,203–25,475 | 2,189–2,190 MiB | 160–161 ms |
| 8 × 2 | 25,444–25,536 | 1,322–1,324 MiB | 159–160 ms |
| 4 × 4 | 27,510–27,968 | 855–862 MiB | 146–148 ms |

Four passes of four sequences reduced peak tensor allocation by **60.6–61.0%** and increased throughput by **9.2–9.8%** relative to a single pass of sixteen. This configuration kept the allocation below 1 GiB. The [benchmark](tools/benchmark_training.py) uses a small memory-mapped stream of synthetic IDs. These timings describe one GPU and do not measure convergence or large-corpus storage performance.

The maximum absolute loss difference between matched timed updates was below 0.000001. A separate [small-model test](tests/test_accumulation.py) compares the loss, gradients and parameters after one AdamW update. These checks constrain numerical error in the comparison without establishing equivalence over a full training run.

## 5. Checkpoint recovery and the cost of interruptions

A saved model could pass the original serialization test and still diverge on its very next update. My earlier loop saved the index of the step it had just executed. On restart it repeated that index and reset the random sequence used to choose training windows. In [ten paired CPU cases](docs/performance/legacy_replay.json), correcting only the counter produced the intended number of updates but **zero matching final models**.

The [revised loop](cs336_basics/train_loop.py) records the next update and saves random state after validation. In separate writer and reader processes, all **10 CPU and 10 GPU** continuations reproduced the remaining sampled windows, losses and learning rates exactly. Final model, optimizer and random states also matched their respective uninterrupted references. The [cross-process test](tools/verify_resume.py) uses five seeds and two restart points per seed.

![Elapsed time and the cost of saving, loading and repeating updates across four checkpoint intervals.](docs/figures/checkpoint_cost.png)

*Figure 8. A separate 2.96M-parameter Transformer trained on the included TinyStories sample. Each point averages three timing blocks on the RTX 4060 Laptop GPU. The timing experiment reloads a checkpoint inside a running process. The cross-process test above measures correctness separately.*

| Updates between saves | No interruption | One interruption | Two interruptions | Repeated updates across the three two-interruption runs |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 24.30 s | 24.77 s | 27.41 s | 24 / 66 / 56 |
| 100 | 23.09 s | 24.84 s | 26.31 s | 124 / 116 / 106 |
| 200 | 23.47 s | 26.54 s | 30.53 s | 324 / 316 / 206 |
| 500 | 22.54 s | 29.85 s | 37.37 s | 224 / 616 / 906 |

Saving every 500 updates had the shortest mean uninterrupted run. With two interruptions, switching from 500 to 100 reduced mean elapsed time by **11.06 s (29.6%)**. The 50-update policy spent the least time on writes and recovery combined. Variation in ordinary training time was large enough to reverse the order of 50 and 100 in the wall-clock comparison. I would retain both settings for a longer study.

![Checkpoints and repeated work when interruptions occur after updates 334 and 782.](docs/figures/checkpoint_replay.png)

*Figure 9. In the second block, a 500-update interval forced a restart from initialization after update 334. The next interruption cost another 282 updates. The 50-update interval lost only 34 and 32 updates at the same two points.*

[Methods, uncertainty and reproduction](docs/checkpoint_recovery.md) · [Raw timings](docs/performance/checkpoint_intervals.json) · [CPU](docs/performance/resume_cpu.json) · [GPU](docs/performance/resume_cuda.json) · [Regression tests](tests/test_checkpoint_resume.py)

## 6. Reproduction and verification

The first four commands use only Python's standard library and the included records. They check logged perplexity, rederive throughput, compare matched evaluations and audit the checkpoint experiments.

```bash
python tools/read_logs.py
python tools/check_profile.py
python tools/compare_runs.py
python tools/check_recovery.py
```

Use Linux with Python 3.12 or 3.13 for the tests. The last two commands need CUDA and generate their own input data.

```bash
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked python tools/benchmark_training.py --effective-batch 16 --batches 4 8 16
uv run --locked python tools/benchmark_training.py --effective-batch 16 --batches 16 8 4
```

The [latest test run](docs/test-checkpoint.txt) recorded **61 passed and 1 unexpected pass**. The assignment marks a tokenizer memory test as an expected failure on Linux. That test passed in this run. [Previous run](docs/test-accumulation.txt) · [Component checks](docs/component-tests.txt). The [figure script](tools/plot_evidence.py) uses Matplotlib. The [checkpoint study](docs/checkpoint_recovery.md#5-reproduction) includes commands to repeat the fault experiments and rebuild Figures 8 and 9. Full corpora, token arrays and training checkpoints stay outside the repository.

## Attribution

I implemented the tokenizer, model components, optimizer and training experiments as an independent study of [Stanford CS336](https://cs336.stanford.edu/), using PyTorch tensor operations and selected library layers. The [assignment](https://github.com/stanford-cs336/assignment1-basics) provides starter materials, fixtures and the original tests. The checkpoint recovery extension, follow-up experiments, analysis scripts, regression tests, SiLU adapter repair, normalization flag fix and documentation used AI assistance. See [LICENSE](LICENSE).
