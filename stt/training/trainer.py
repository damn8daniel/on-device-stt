"""Training loop for the CTC ASR model.

Implements training with:
- Warmup + cosine annealing learning rate schedule
- Gradient clipping
- Gradient accumulation
- Validation with WER metric
- Checkpoint saving
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from stt.models.ctc import CTCModel
from stt.evaluation.metrics import compute_wer
from stt.training.tokenizer import CharTokenizer


class WarmupCosineScheduler:
    """Learning rate scheduler: linear warmup + cosine decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-6,
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]["lr"]
        self.step_count = 0

    def step(self) -> float:
        self.step_count += 1
        lr = self._compute_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _compute_lr(self) -> float:
        if self.step_count < self.warmup_steps:
            # Linear warmup
            return self.base_lr * self.step_count / max(self.warmup_steps, 1)
        else:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / max(
                self.total_steps - self.warmup_steps, 1
            )
            progress = min(progress, 1.0)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1 + math.cos(math.pi * progress)
            )


class Trainer:
    """CTC ASR model trainer.

    Args:
        model: CTCModel instance
        tokenizer: character tokenizer (for decoding during validation)
        learning_rate: peak learning rate
        warmup_steps: LR warmup steps
        grad_clip: gradient clipping norm
        accumulate_grad_batches: gradient accumulation steps
        checkpoint_dir: directory for saving checkpoints
        device: training device
    """

    def __init__(
        self,
        model: CTCModel,
        tokenizer: CharTokenizer,
        learning_rate: float = 0.001,
        warmup_steps: int = 10000,
        grad_clip: float = 5.0,
        accumulate_grad_batches: int = 4,
        checkpoint_dir: str | Path = "checkpoints",
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.grad_clip = grad_clip
        self.accumulate_grad_batches = accumulate_grad_batches
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.98),
            weight_decay=0.01,
        )

        self.global_step = 0
        self.best_wer = float("inf")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        max_epochs: int = 100,
        log_interval: int = 100,
    ) -> dict:
        """Run the training loop.

        Args:
            train_loader: training data loader
            val_loader: optional validation data loader
            max_epochs: maximum number of epochs
            log_interval: log every N steps

        Returns:
            Training history dict
        """
        total_steps = max_epochs * len(train_loader) // self.accumulate_grad_batches
        scheduler = WarmupCosineScheduler(
            self.optimizer, warmup_steps=10000, total_steps=total_steps
        )

        history = {"train_loss": [], "val_wer": []}

        for epoch in range(max_epochs):
            epoch_loss = self._train_epoch(train_loader, scheduler, log_interval, epoch)
            history["train_loss"].append(epoch_loss)

            print(f"Epoch {epoch + 1}/{max_epochs} | Train Loss: {epoch_loss:.4f}")

            if val_loader is not None:
                val_wer = self._validate(val_loader)
                history["val_wer"].append(val_wer)
                print(f"  Val WER: {val_wer:.2%}")

                if val_wer < self.best_wer:
                    self.best_wer = val_wer
                    self._save_checkpoint(f"best_model.pt", epoch, val_wer)

            # Save periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self._save_checkpoint(f"epoch_{epoch + 1}.pt", epoch, epoch_loss)

        return history

    def _train_epoch(
        self,
        loader: DataLoader,
        scheduler: WarmupCosineScheduler,
        log_interval: int,
        epoch: int,
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(loader):
            features = batch["features"].to(self.device)
            feature_lengths = batch["feature_lengths"].to(self.device)
            tokens = batch["tokens"].to(self.device)
            token_lengths = batch["token_lengths"].to(self.device)

            loss = self.model.compute_loss(
                features, feature_lengths, tokens, token_lengths
            )
            loss = loss / self.accumulate_grad_batches
            loss.backward()

            if (batch_idx + 1) % self.accumulate_grad_batches == 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad()
                scheduler.step()
                self.global_step += 1

            total_loss += loss.item() * self.accumulate_grad_batches
            num_batches += 1

            if (batch_idx + 1) % log_interval == 0:
                avg = total_loss / num_batches
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"  [{epoch + 1}] Step {batch_idx + 1}/{len(loader)} "
                    f"| Loss: {avg:.4f} | LR: {lr:.2e}"
                )

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> float:
        """Run validation and compute WER."""
        self.model.eval()
        all_refs = []
        all_hyps = []

        for batch in loader:
            features = batch["features"].to(self.device)
            feature_lengths = batch["feature_lengths"].to(self.device)
            tokens = batch["tokens"]
            token_lengths = batch["token_lengths"]

            # Greedy decode
            decoded = self.model.greedy_decode(features, feature_lengths)

            for i in range(len(decoded)):
                ref_tokens = tokens[i][: token_lengths[i]].tolist()
                ref_text = self.tokenizer.decode(ref_tokens)
                hyp_text = self.tokenizer.decode(decoded[i])
                all_refs.append(ref_text)
                all_hyps.append(hyp_text)

        wer = compute_wer(all_refs, all_hyps)
        return wer

    def _save_checkpoint(self, filename: str, epoch: int, metric: float) -> None:
        """Save model checkpoint."""
        path = self.checkpoint_dir / filename
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": self.global_step,
                "best_wer": self.best_wer,
                "metric": metric,
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Load a checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint.get("global_step", 0)
        self.best_wer = checkpoint.get("best_wer", float("inf"))
