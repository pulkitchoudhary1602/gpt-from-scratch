import torch
from torch.utils.data import DataLoader

try:
    import wandb
except ImportError:
    wandb = None

from config import GPTConfig
from model.gpt import GPT
from data.dataset import load_data
from training.trainer import Trainer
from utils.helpers import count_parameters
from dataclasses import asdict

#read input->tokenise->encode->split into train/val->create dataset object

if __name__ == "__main__":

    config = GPTConfig()

    train_dataset, val_dataset, total_tokens, train_tokens, val_tokens = load_data(
        config.context_len
    )

    train_loader = DataLoader(
    train_dataset,
    batch_size=config.batch_size,
    shuffle=True,
    )

    val_loader = DataLoader(
    val_dataset,
    batch_size=config.batch_size,
    shuffle=False,
    )

    model = GPT(config)

    print(f"Model Parameters: {count_parameters(model):,}")

    if wandb is not None:
        wandb.init(
            project="gpt-from-scratch",
            config=asdict(config),
        )
    
    trainer = Trainer(model, config)
    trainer.train(train_loader, val_loader)




