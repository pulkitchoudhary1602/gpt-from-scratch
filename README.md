# GPT From Scratch

A GPT-style autoregressive language model built **entirely from scratch** in PyTorch — no HuggingFace, no LlamaIndex, no high-level wrappers.

Trained on TinyShakespeare to generate Shakespeare-style text. Every component is implemented directly: tokenizer, embeddings, multi-head causal self-attention, feedforward blocks, training loop, and text generation.

---

## Generated Output

After 5000 steps of training:

```
To be here;
But lately man, you were can 'em the pleasure.
Therefore, to arm not a brair of his;
But like him, with a ready provided
Before his officer upon Thomas Montena's.
Farewell, like no modest nor o
```

---

## Results

| Metric | Value |
|--------|-------|
| Parameters | 10,770,816 (~10M) |
| Final train loss | 1.2165 |
| Final val loss | 1.4753 |
| Training steps | 5000 |
| Training time | ~35 mins (Colab T4 GPU) |
| Dataset | TinyShakespeare (~1M tokens) |

> Andrej Karpathy's nanoGPT achieves ~1.47 val loss on the same dataset. This implementation matches that benchmark.

---

## Architecture

```
Input Token IDs  (B, T)
        │
        ▼
Token Embedding  (B, T, 384)
        +
Positional Embedding  (T, 384)
        │
        ▼
Dropout
        │
        ▼
Transformer Block × 6
  ├── LayerNorm
  ├── Multi-Head Causal Self-Attention (6 heads)
  │     ├── Q, K, V projections
  │     ├── Scaled dot-product attention
  │     ├── Causal mask (lower triangular)
  │     └── Output projection
  ├── Residual connection
  ├── LayerNorm
  ├── FeedForward (384 → 1536 → 384, GELU)
  └── Residual connection
        │
        ▼
Final LayerNorm
        │
        ▼
Linear (384 → 65)  →  Logits  (tied with token embedding)
        │
        ▼
Cross Entropy Loss (training)
Softmax + Top-k Sampling (inference)
```

### Model Spec

| Component | Value |
|-----------|-------|
| Layers | 6 |
| Attention heads | 6 |
| Embedding dim (d_model) | 384 |
| FFN hidden dim (d_ff) | 1536 |
| Context length | 256 tokens |
| Tokenizer | Character-level (vocab size 65) |
| Positional encoding | Learned embeddings |
| Normalization | Pre-LayerNorm |
| Activation | GELU |
| Weight tying | token_emb ↔ lm_head |
| Initialization | GPT-2 style (std=0.02) |

---

## Project Structure

```
gpt_from_scratch/
├── config.py                  # All hyperparameters in one place
├── train.py                   # Entry point — run this to train
├── data/
│   ├── tokenizer.py           # Character-level tokenizer (encode/decode)
│   └── dataset.py             # Data loading, train/val split, batch sampling
├── model/
│   ├── attention.py           # Multi-head causal self-attention
│   ├── feedforward.py         # Position-wise FFN with GELU
│   ├── block.py               # Full transformer block
│   └── gpt.py                 # GPT model (puts it all together)
├── training/
│   └── trainer.py             # Training loop, evaluation, W&B logging, checkpointing
├── generate/
│   └── generate.py            # Text generation with temperature + top-k sampling
├── utils/
│   └── helpers.py             # Parameter counter, device detection, seed setter
├── assets/
│   └── loss_curve.png         # W&B training curves
├── notebook.ipynb             # Colab notebook — run in one click
├── requirements.txt           # Dependencies
└── .gitignore
```

---

## Quickstart

### Run in Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pulkitchoudhary1602/gpt-from-scratch/blob/main/notebook.ipynb)

### 1. Clone and install
```bash
git clone https://github.com/pulkitchoudhary1602/gpt-from-scratch
cd gpt-from-scratch
pip install -r requirements.txt
```

### 2. Train
```bash
python train.py
```

Downloads TinyShakespeare automatically on first run. Trains for 5000 steps with W&B logging.

### 3. Generate text
```bash
python generate/generate.py
```

Loads the best checkpoint and generates 200 tokens from the prompt `"To be"`.

---

## Training Details

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| LR schedule | Cosine decay with linear warmup |
| Warmup steps | 100 |
| Min LR | 3e-5 |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Batch size | 64 |
| Dropout | 0.1 |
| Betas | (0.9, 0.95) |

### Loss Curve
![Loss Curve](assets/loss_curve.png)

---

## Key Concepts Implemented

- **Causal self-attention** — model attends only to past tokens via lower triangular mask
- **Multi-head attention** — 6 parallel heads capture different semantic relationships
- **Learned positional embeddings** — position information injected at input
- **Pre-LayerNorm** — applied before attention and FFN for training stability
- **Residual connections** — gradient highway enabling deep network training
- **Weight tying** — `lm_head` and `token_emb` share weights, reducing parameters by 24,960
- **GPT-2 style initialization** — std=0.02 prevents softmax saturation across deep layers
- **Cosine LR schedule with warmup** — stable training, smooth decay
- **Gradient clipping** — prevents exploding gradients
- **Top-k sampling with temperature** — controls generation diversity

---

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al. (2017)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — GPT-3 paper
- [Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT) — reference implementation
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Jay Alammar
