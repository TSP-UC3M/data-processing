"""PyTorch neural network (MLP) with early stopping on the validation set.

Used by scripts/07_mlp.py for the three representations. The test set is never seen here.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


class SparseInputLinear(nn.Linear):
    """First layer that accepts a sparse input (TF-IDF): sparse x dense product, without densifying."""

    def forward(self, x):
        if x.is_sparse:
            return torch.sparse.mm(x, self.weight.t()) + self.bias
        return super().forward(x)


def train_mlp(X_tr, y_tr, X_val, y_val, n_classes, hidden=(512,), dropout=0.3, lr=1e-3, weight_decay=1e-4,
              epochs=60, batch_size=128, patience=5, seed=42):
    """Train an MLP [Linear-ReLU-Dropout]*n + Linear.

    X can be dense (numpy) or sparse (scipy.sparse: the first layer does a sparse product). Loss: cross-entropy
    weighted by the inverse class frequencies. Early stopping on the validation macro-F1:
    returns the BEST model (not the last one), the prediction function and the curves.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    layers, d = [], X_tr.shape[1]
    for i, h in enumerate(hidden):
        layers += [(SparseInputLinear if i == 0 else nn.Linear)(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    net = nn.Sequential(*layers, nn.Linear(d, n_classes))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    counts = np.bincount(y_tr, minlength=n_classes)
    w = torch.tensor(len(y_tr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    y_t = torch.tensor(y_tr)

    def batch(X, idx):
        B = X[idx]
        if hasattr(B, "tocoo"):                       # scipy.sparse -> PyTorch sparse tensor
            B = B.tocoo()
            return torch.sparse_coo_tensor(np.vstack([B.row, B.col]), B.data.astype(np.float32), B.shape)
        return torch.tensor(B, dtype=torch.float32)

    def predict(X):
        net.eval(); out = []
        with torch.no_grad():
            for s in range(0, X.shape[0], 1024):
                out.append(net(batch(X, np.arange(s, min(s + 1024, X.shape[0])))).argmax(1).numpy())
        return np.concatenate(out)

    best, best_ep, best_state = -1.0, 0, None
    curves = {"loss": [], "f1_val": []}
    for ep in range(epochs):
        net.train(); perm = rng.permutation(X_tr.shape[0]); total = 0.0
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            loss = loss_fn(net(batch(X_tr, idx)), y_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        f1 = f1_score(y_val, predict(X_val), average="macro")
        curves["loss"].append(total / len(perm)); curves["f1_val"].append(f1)
        if f1 > best:
            best, best_ep, best_state = f1, ep, copy.deepcopy(net.state_dict())
        elif ep - best_ep >= patience:
            break
    net.load_state_dict(best_state)
    return net, predict, curves, best_ep
