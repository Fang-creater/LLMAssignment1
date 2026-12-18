# Checkpoint recovery in Transformer training

[Training study](../README.md) · [Recovery code](../cs336_basics/checkpoint_layer.py) · [Cross-process test](../tools/verify_resume.py) · [Timing harness](../tools/benchmark_checkpoints.py) · [Raw timings](performance/checkpoint_intervals.json)

A checkpoint should identify the next update well enough to reproduce it. I used that requirement to separate two problems in my training loop. First, the resumed model must see the same training windows and learning rates as a continuous run. Once that holds, I can compare the cost of different save intervals at the same final model state.

## 1. A counterexample at the fourth update

In the [earlier loop](https://github.com/Fang-creater/LLMAssignment1/blob/d5fed02546cf1b52425bdde1ca31ded1e1aebc2c/cs336_basics/train_loop.py#L27-L61), a periodic save after zero-based step 3 contained the weights after **four** updates. The file recorded 3. Resuming at 3 applied an extra update and reused a learning rate. The [sampler](../cs336_basics/data_loading.py) also restarted its random sequence. The repeated index could therefore select an entirely different batch.

The [diagnostic](../tools/replay_legacy.py) held the target at 12 updates and varied two conditions independently. The five seeds were 11, 23, 42, 61 and 83. Each seed was interrupted after four or eight updates. The controls used a small CPU model, synthetic token IDs and an in-memory copy of NumPy's state, all within one Python process.

| Intervention in the earlier loop | Actual updates | Exact remaining step and loss trace | Exact final parameters |
| --- | ---: | ---: | ---: |
| Original behaviour | 13 | 0/10 | 0/10 |
| Advance to the next index | 12 | 0/10 | 0/10 |
| Restore the sampler state | 13 | 0/10 | 0/10 |
| Apply both changes | 12 | 10/10 | 10/10 |

[All 40 control records](performance/legacy_replay.json). Correcting the counter alone produced the right number of updates while still changing the model. A test that compares only the saved weights immediately after loading would miss both effects.

## 2. Recovery contract

After `k` complete optimizer updates, `ckpt_step_k.pt` contains the state for the next zero-based step `k`. For example, the first checkpoint with a save interval of 100 follows steps 0–99. Validation draws windows from the same NumPy generator, so the [loop](../cs336_basics/train_loop.py) saves after validation. An update includes all microbatches, clipping and AdamW.

- **State.** The [versioned training record](../cs336_basics/checkpoint_layer.py) adds `next_step` plus Python, NumPy, PyTorch CPU and active CUDA device random states to model and optimizer state. Restoration takes place after constructing the replacement model. The [course API](../cs336_basics/checkpointing.py) still returns its caller's original iteration value.
- **File publication.** Each save writes to a temporary file in the destination directory, flushes it, calls `fsync` and replaces the destination with `os.replace`. Tests inject serialization and replacement errors and check that the previous file survives. This covers interrupted writes under local filesystem semantics. Power loss and distributed filesystems remain untested.
- **Schedule.** Use the original data, architecture, batch and accumulation sizes, evaluation cadence, learning-rate settings, total training horizon and device environment. The cosine schedule depends on `total_steps`. Its value must stay fixed even for an early restart. The checkpoint does not embed the corpus or validate all command-line settings.
- **Older files.** Historical periodic saves recorded the last executed index. Historical final saves recorded the completed count. When consistent, the repository's AdamW time counters identify the format. For an ambiguous file, supply `--legacy_checkpoint periodic` or `--legacy_checkpoint final` according to its origin. These files lack the random state needed for exact replay.

### Verification across Python processes

A writer trained uninterrupted models and exited. A separate interpreter then resumed from each on-disk checkpoint. Both processes used the actual training entry point. The check included gradient accumulation over two batches and validation every three steps. The first restart therefore crosses a validation boundary. Synthetic inputs served only to make every sampled window observable.

| Device | Seeds × restart points | Identical sampled offsets, losses and learning rates | Identical final model, optimizer and random states |
| --- | ---: | ---: | ---: |
| [CPU, one thread](performance/resume_cpu.json) | 5 × 2 | 10/10 | 10/10 |
| [RTX 4060 Laptop GPU](performance/resume_cuda.json) | 5 × 2 | 10/10 | 10/10 |

The [verifier](../tools/verify_resume.py) checks the remaining sequence of training and validation events and uses zero numerical tolerance on each device separately. Each device has its own reference runs. [Boundary tests](../tests/test_checkpoint_resume.py) cover final checkpoints, intervals that do not divide the run length, final-only saves, malformed counters, legacy files and failed writes.

## 3. Measuring the checkpoint interval

I compared 50, 100, 200 and 500 updates between saves. Every trial completed **1,000 effective updates** of a 2,962,048-parameter model on the [included TinyStories sample](../tests/fixtures/tinystories_sample_5M.txt). A smaller model made repeated fault injection practical. The 22.7M-parameter experiments reported on the project page use a different workload.

![A timing comparison across four save intervals. Mean elapsed time rises most sharply for the 500-update interval under two rollbacks.](figures/checkpoint_cost.png)

Each cell below reports the mean and observed range in seconds across three blocks. The final save counts towards wall time. The four intervals use identical failure locations within a block.

| Save every | Saves per run | No rollback | One rollback | Two rollbacks |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 20 | 24.30 (22.30–25.85) | 24.77 (23.00–26.67) | 27.41 (24.97–28.70) |
| 100 | 10 | 23.09 (22.18–24.04) | 24.84 (23.69–26.24) | 26.31 (25.08–28.39) |
| 200 | 5 | 23.47 (22.38–24.14) | 26.54 (24.23–28.39) | 30.53 (29.21–32.28) |
| 500 | 2 | 22.54 (21.85–23.42) | 29.85 (22.50–35.58) | 37.37 (26.95–44.06) |

### Where the time went

The two-rollback runs illustrate why I measured elapsed time and individual components separately. Each row gives mean seconds across three schedules. The residual includes ordinary useful training, synchronisation and loop overhead. Rounding can affect the last decimal.

| Interval | Checkpoint writes | Rebuild and load | Repeated training | Residual | Total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1.603 | 0.086 | 1.162 | 24.563 | 27.41 |
| 100 | 0.752 | 0.085 | 2.762 | 22.711 | 26.31 |
| 200 | 0.626 | 0.089 | 6.618 | 23.197 | 30.53 |
| 500 | 0.164 | 0.080 | 13.738 | 23.386 | 37.37 |

Saving every 50 updates had the smallest combined write, reload and replay cost (2.85 s). The 100-update interval had the shortest mean wall time (26.31 s). The residual differed by 1.85 s between those two settings, larger than the 0.75 s difference in the measured components. I would repeat these close comparisons under controlled load before ranking the two policies.

### Why the interruption position matters

![For failures at updates 334 and 782, the four policies repeat 66, 116, 316 and 616 updates.](figures/checkpoint_replay.png)

An interruption after `t` completed updates with interval `k` costs `t % k` repeated updates when every scheduled save has succeeded. In block 2 the 500-update policy first had to restart from initialization, then from update 500. It repeated 334 + 282 = 616 updates. The 50-update policy repeated 34 + 32 = 66. With one rollback at update 571, both 100 and 500 last saved at 500 and both repeated 71 updates.

| Block | Interruption after these updates | Repeated updates with two rollbacks, in interval order 50 / 100 / 200 / 500 |
| ---: | --- | --- |
| 1 | 153 and 571 | 24 / 124 / 324 / 224 |
| 2 | 334 and 782 | 66 / 116 / 316 / 616 |
| 3 | 467 and 939 | 56 / 106 / 206 / 906 |

The one-rollback condition uses only the later event in each block. Each event fires once. These fixed scenarios expose sensitivity to timing. They do not estimate a probability distribution of real failures.

## 4. Protocol and limits

- **Input and model.** The [tokenizer](../data/hf_ts_train_tokenizer/tokenizer.json) produced 1,284,019 token IDs. A two-layer decoder with width 128, four attention heads and feed-forward width 352 processed four 64-token windows per update. Every trial used 256,000 useful prediction positions. The data were resident in memory.
- **Execution.** Python 3.13.16, PyTorch 2.11.0+cu130, FP32 and one CPU thread under WSL2. Checkpoints used a local ext4 directory in `/var/tmp`. A trained checkpoint occupied about 33.9 MiB. A separate 24-update warm-up exercised saving and recovery. A seeded shuffle varied the order of the 12 trials within each block.
- **Fault model.** The harness discards the live model and optimizer, constructs new objects and reads the last checkpoint from disk. CUDA stays active. The timer includes file writes, model reconstruction, loading and recomputation. It excludes initial setup, a step-zero recovery image, tokenisation, validation, final digest calculation and cleanup. There is no process startup, device reset, queue delay or network transfer in these timings. Reads can hit the page cache.
- **Integrity.** The [36 trial records](performance/checkpoint_intervals.json) contain individual write sizes and durations, rollback boundaries and time components. The 36 trials required 40,652 optimizer updates, including 4,652 recomputations. Every repeated loss and learning rate was checked against its earlier value. The hashes of the useful training trace, final parameters and optimizer state matched across all policies. Timing uses CUDA synchronisation at measurement boundaries.
- **Interpretation.** All runs used training seed 42. There are three schedules, one laptop and no control over GPU boost or concurrent host activity. The ranges describe these runs only. Time to a target validation loss, independent worker failures and coordinated multi-GPU recovery remain open experiments.

## 5. Reproduction

From the repository root on Linux or WSL, run `python tools/check_recovery.py` to validate the released records with the Python standard library. Training requires the project environment. The full benchmark uses the optional tokenizer dependency and writes about 11 GiB cumulatively across trials. Temporary files are removed between trials. Use a local disk for comparable write timings. The CPU smoke run exercises the same protocol on a smaller schedule.

```bash
uv sync --locked
uv run --locked python -m pytest -q tests/test_checkpoint_resume.py tests/test_serialization.py
uv run --locked python tools/verify_resume.py --device cpu
uv run --locked python tools/verify_resume.py --device cuda
uv run --locked --with tokenizers==0.23.3 python tools/benchmark_checkpoints.py \
  --smoke --device cpu --output runs/smoke.json
uv run --locked --with tokenizers==0.23.3 python tools/benchmark_checkpoints.py \
  --device cuda --scratch /var/tmp --output runs/intervals.json
uv run --no-project --python 3.13 --with matplotlib python tools/plot_checkpoints.py
```

Choose new benchmark output paths for repeat runs. Plotting uses the archived results. To repeat the initial CPU diagnostic with the previous training code, run the following from a Git clone with the original commit available.

```bash
repo="$PWD"
old=$(mktemp -d)
git archive d5fed02 -- cs336_basics tests | tar -x -C "$old"
(cd "$old" && "$repo/.venv/bin/python" -B "$repo/tools/replay_legacy.py")
```

To resume a training run, keep the original training arguments and add `--resume_from runs/ts/checkpoints/ckpt_step_5000.pt` for a file produced after 5,000 updates. Use a separate log directory for the resumed segment to avoid appending to a discarded suffix. Set `--save_interval 0` for a final checkpoint only. The normal default remains 5,000.

The checkpoint extension, diagnostics, benchmarking and report were developed with AI assistance. The scripts, logs and [test record](test-checkpoint.txt) document the scope of the results.
