import math
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

try:
    import wandb
except ImportError:
    wandb = None


class Trainer:

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self.model.to(self.device)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay, #Wnew=Wold-lr*gradient-lr*weight_Decay*Wold,redcues overfitting
            betas=config.betas,   #accounts previous graident, m=b1*m+(1-b)*g
        )

        self.scheduler = LambdaLR(
            self.optimizer,
            lr_lambda=self._lr_lambda
        )

        self.best_val_loss = float("inf")

        self.ckpt_dir = Path(config.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _lr_lambda(self, step):
        if step < self.config.warmup_steps:
            return step / max(1, self.config.warmup_steps)

        progress = (step - self.config.warmup_steps) / max(1, self.config.max_steps - self.config.warmup_steps)
        progress = min(1.0, progress)

        cosine = 0.5 * (1 + math.cos(math.pi * progress))

        min_lr_scale = self.config.min_lr / self.config.learning_rate

        return min_lr_scale + (1 - min_lr_scale) * cosine

    @torch.no_grad()   # do not track gradients
    def evaluate(self, dataloader):
        self.model.eval()  # dropout is disabled

        total_loss = 0.0
        total_batches = 0

        for x, y in dataloader:
            x = x.to(self.device)
            y = y.to(self.device)

            _, loss = self.model(x, y)  

            total_loss += loss.item()
            total_batches += 1

        self.model.train()  # model to training mode

        return total_loss / total_batches  # returns average loss

    def save_checkpoint(self, step, val_loss):
        checkpoint = {
            "step": step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "val_loss": val_loss,
        }

        torch.save(checkpoint, self.ckpt_dir / "best.pt")

    def train(self, train_loader, val_loader):
        self.model.train()

        train_iter = iter(train_loader)

        for step in range(1, self.config.max_steps + 1):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()

            _, loss = self.model(x, y)

            loss.backward()

            clip_grad_norm_(self.model.parameters(), self.config.grad_clip)  #prevents exploding gradient problem by reducing vecotr length but preserving direction

            self.optimizer.step()  #updates weight
            self.scheduler.step()  #updates learning rate

            if step % self.config.eval_interval == 0:
                val_loss = self.evaluate(val_loader)

                lr = self.optimizer.param_groups[0]["lr"]

                print(
                    f"Step {step:6d} | "
                    f"train={loss.item():.4f} | "
                    f"val={val_loss:.4f} | "
                    f"lr={lr:.6e}"
                )

                if wandb is not None:
                    wandb.log({
                        "step": step,
                        "train_loss": loss.item(),
                        "val_loss": val_loss,
                        "learning_rate": lr,
                    })

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(step, val_loss)