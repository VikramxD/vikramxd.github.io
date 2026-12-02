---
title: scaled dot-product attention, written down
date: 2026-12-02
description: a short note on why we divide by sqrt(d_k).
tags: [ml, math]
---

attention takes queries $Q \in \mathbb{R}^{n \times d_k}$, keys $K$, and values $V$ and computes

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

## why $\sqrt{d_k}$?

if the entries of $q$ and $k$ are independent with mean $0$ and variance $1$, then

$$
\operatorname{Var}(q \cdot k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k
$$

so dot products grow like $\sqrt{d_k}$. large logits push softmax into saturated regions where gradients vanish. dividing by $\sqrt{d_k}$ brings the variance back to $1$.

## in code

```python
import torch

def attention(q, k, v):
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / d_k**0.5
    return scores.softmax(dim=-1) @ v
```

> takeaway: scaling is about keeping softmax in its useful range, not about the math being wrong without it.

the $\sqrt{d_k}$ trick goes back to the original transformer paper.[^1]

[^1]: vaswani et al., "attention is all you need", 2017.
