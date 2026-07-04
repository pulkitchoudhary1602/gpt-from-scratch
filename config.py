import torch
from dataclasses import dataclass, field

@dataclass
class GPTConfig:
    vocab_size: int = 65
    context_len: int = 256
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 384
    d_ff: int = 1536
    dropout: float = 0.1
    batch_size: int = 64
    max_steps: int = 5000
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_steps: int = 50
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple = field(default_factory=lambda: (0.9, 0.95))
    warmup_steps: int = 100
    min_lr: float = 3e-5
    checkpoint_dir: str = "checkpoints/"