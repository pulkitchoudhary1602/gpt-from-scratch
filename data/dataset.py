from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from data.tokenizer import encode  


DATA_PATH = Path(__file__).parent / "input.txt"


def load_data(block_size: int, val_split: float = 0.9):
    text = DATA_PATH.read_text(encoding="utf-8")
    data = torch.tensor(encode(text), dtype=torch.long)

    split = int(val_split * len(data))
    train_data = data[:split]
    val_data = data[split:]

    return ShakespeareDataset(train_data, block_size), ShakespeareDataset(val_data, block_size), len(data), len(train_data), len(val_data)


class ShakespeareDataset(Dataset):

    def __init__(self, data: torch.Tensor, block_size: int):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size - 1    #How many training samples can this dataset provide

    def __getitem__(self, idx: int):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


if __name__ == "__main__":
    block_size = 8
    batch_size = 4

    train_dataset, val_dataset, total, n_train, n_val = load_data(block_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    print(f"Total Tokens      : {total}")
    print(f"Training Tokens   : {n_train}")
    print(f"Validation Tokens : {n_val}")
    print(f"Training Samples  : {len(train_dataset)}")

    x, y = next(iter(train_loader))

    print(f"\nInput Batch\n{x}")
    print(f"\nTarget Batch\n{y}")
    print(f"\nInput Shape : {x.shape}")
    print(f"Target Shape: {y.shape}")