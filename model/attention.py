import math

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()

        # Number of attention heads
        self.n_heads = config.n_heads

        # Dimension handled by each head
        self.d_head = config.d_model // config.n_heads

        # Query, Key and Value projection layers
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)

        # Output projection
        self.out_proj = nn.Linear(config.d_model, config.d_model)

        # Dropout layer
        self.dropout = nn.Dropout(config.dropout)

        # Lower triangular causal mask
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(config.context_len, config.context_len))
        )

    def forward(self, x):

        # x.shape = (B, T, C)
        B, T, C = x.shape

        # Project input into Query, Key and Value
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Split the embedding dimension into multiple heads
        # (B, T, C) -> (B, T, H, D)
        Q = Q.view(B, T, self.n_heads, self.d_head)
        K = K.view(B, T, self.n_heads, self.d_head)
        V = V.view(B, T, self.n_heads, self.d_head)

        # Move the head dimension before the token dimension
        # (B, T, H, D) -> (B, H, T, D)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)

        # Apply causal mask
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,      #when mask is true replace with -inf 
            float("-inf")                #when mask is false keep original value
        )

        # Convert scores into probabilities
        weights = torch.softmax(scores, dim=-1)

        # Apply dropout
        weights = self.dropout(weights)

        # Apply attention weights to Value vectors
        out = weights @ V

        # Merge attention heads
        # (B, H, T, D) -> (B, T, H, D)
        out = out.transpose(1, 2)

        # Make memory contiguous before reshaping
        out = out.contiguous()

        # (B, T, H, D) -> (B, T, C)
        out = out.view(B, T, C)

        # Final output projection
        out = self.out_proj(out)

        return out

