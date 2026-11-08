"""Outils communs à toutes les expériences : labels, partition figée, sauvegarde des prédictions.

Chaque expérience enregistre ses prédictions de validation et de test dans results/preds/<nom>.npz
et une ligne dans results/registry.csv. L'évaluation finale (scripts/10_evaluate.py) ne relit que ces
fichiers : toutes les comparaisons portent donc exactement sur les mêmes documents de test.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

SEED = 42
RESULTS = Path("results")


def load(level: int = 2):
    """Renvoie df, indices (train, val, test), y encodé 0..M-1, encodeur, noms des classes."""
    df = pd.read_pickle("data/dataset.pkl")
    s = np.load("data/split_indices.npz")
    tr, va, te = s["train"], s["val"], s["test"]
    col = "y2" if level == 2 else "y1"
    le = LabelEncoder().fit(df[col].values[tr])
    y = le.transform(df[col].values)
    return df, (tr, va, te), y, le


def macro_f1(y, p):
    return f1_score(y, p, average="macro")


def save(name: str, level: int, representation: str, model: str, params: dict,
         y_val, pred_val, y_test, pred_test, proba_test=None, extra: dict | None = None):
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "preds" / f"{name}.npz", pred_val=pred_val, pred_test=pred_test,
                        **({"proba_test": proba_test.astype(np.float32)} if proba_test is not None else {}))
    row = {"name": name, "level": level, "representation": representation, "model": model,
           "params": json.dumps(params, default=str),
           "val_macro_f1": macro_f1(y_val, pred_val), "val_accuracy": accuracy_score(y_val, pred_val),
           "test_macro_f1": macro_f1(y_test, pred_test), "test_accuracy": accuracy_score(y_test, pred_test),
           "time": time.strftime("%Y-%m-%d %H:%M"), **(extra or {})}
    reg = RESULTS / "registry.csv"
    old = pd.read_csv(reg) if reg.exists() else pd.DataFrame()
    if len(old):
        old = old[old["name"] != name]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(reg, index=False)
    print(f"[{name}] val macro-F1 {row['val_macro_f1']:.3f} | test macro-F1 {row['test_macro_f1']:.3f} "
          f"acc {row['test_accuracy']:.3f}  {params}")
    return row
