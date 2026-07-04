import torch.nn as nn

from model.attention import CausalSelfAttention
from model.feedforward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(self, config):
        super().__init__()

        # Multi-Head Causal Self-Attention
        self.attn = CausalSelfAttention(config)

        # FeedForward Network
        self.ff = FeedForward(config)

        # Layer Normalization
        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)

    def forward(self, x):

        # LayerNorm -> Attention -> Residual Connection
        x = x + self.attn(self.ln1(x))

        # LayerNorm -> FeedForward -> Residual Connection
        x = x + self.ff(self.ln2(x))

        return x