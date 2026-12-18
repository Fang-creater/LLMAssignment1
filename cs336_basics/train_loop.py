import math
import random

import numpy as np
import torch

from config import parse_config
from data_layer import create_dataloader
from model_layer import create_model, create_optimizer
from train_step import train_step
from eval_layer import evaluate
from checkpoint_layer import save_ckpt, load_ckpt
from log_layer import log_train, log_eval
from experiment_logger import ExperimentLogger


def main():
    args = parse_config()
    if args.save_interval < 0 or args.total_steps < 1:
        raise ValueError("Use a non-negative save_interval and a positive total_steps.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_data = create_dataloader(args.train_data)
    val_data = create_dataloader(args.val_data) if args.val_data else None

    model = create_model(args, args.device)
    optimizer = create_optimizer(model, args)

    start_step = 0
    if args.resume_from is not None:
        start_step = load_ckpt(model, optimizer, args.resume_from, legacy=args.legacy_checkpoint)
        if start_step > args.total_steps:
            raise ValueError("Checkpoint is beyond the requested total number of updates.")
        print(f"[Checkpoint] Resuming at update {start_step}")

    logger = ExperimentLogger(args.log_dir, args.experiment_name)

    model.train()
    for step in range(start_step, args.total_steps):
        metrics = train_step(step, model, optimizer, train_data, args)

        if step % args.log_interval == 0:
            log_train(metrics)
            logger.log_train_step(
                step=step,
                loss=metrics["loss"],
                lr=metrics["lr"],
                tokens_per_sec=metrics["tokens_per_sec"],
            )

        if val_data is not None and step % args.eval_interval == 0 and step > 0:
            val_loss = evaluate(model, val_data, args)
            log_eval(step, val_loss)
            logger.log_eval_step(
                step=step,
                val_loss=val_loss,
                val_ppl=math.exp(val_loss),
            )

        # Validation also samples windows. Save after every operation that consumes RNG.
        next_step = step + 1
        if next_step == args.total_steps or (args.save_interval and next_step % args.save_interval == 0):
            path = save_ckpt(model, optimizer, next_step, args.checkpoint_dir)
            print(f"[Checkpoint] Completed {next_step} updates. Saved {path}")

    print("[Train] Done!")


if __name__ == "__main__":
    main()
