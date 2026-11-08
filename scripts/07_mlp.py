"""Réseau de neurones PyTorch (MLP) sur chacune des trois représentations, niveau 2 (ou 1).

Architecture : entrée -> [Linear -> ReLU -> Dropout] x n -> Linear (scores des classes).
Perte : entropie croisée pondérée par l'inverse de la fréquence des classes (problème déséquilibré).
Optimiseur : Adam, weight decay ; mini-lots de 128 ; early stopping sur le macro-F1 de validation
(patience 5), on garde le MEILLEUR modèle. Petite grille (couches cachées, dropout) choisie sur la validation.
Usage : py scripts/07_mlp.py [tfidf|w2v|roberta|all] [--level 1]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import SEED, load, save  # noqa: E402
from src.models import train_mlp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rep", nargs="?", default="all")
ap.add_argument("--level", type=int, default=2)
ap.add_argument("--hidden", default=None, help="config fixe, ex. 512 ou 512,128 (sinon grille)")
ap.add_argument("--dropout", type=float, default=None)
args = ap.parse_args()
torch.set_num_threads(2)
df, (tr, va, te), y, le = load(level=args.level)
n_classes = len(le.classes_)


def representation(rep):
    if rep == "tfidf":
        return sparse.load_npz("data/tfidf_train.npz").tocsr(), sparse.load_npz("data/tfidf_val.npz").tocsr(), sparse.load_npz("data/tfidf_test.npz").tocsr()
    if rep == "w2v":
        # meilleure variante Word2Vec retenue par 05_word2vec.py (sur la validation)
        reg = pd.read_csv("results/registry.csv")
        r = reg[reg["representation"].str.startswith("Word2Vec") & (reg["level"] == 2)].sort_values("val_macro_f1").iloc[-1]
        Z = np.load(f"data/w2v_{json.loads(r['params'])['variant']}.npy")
    else:
        reg = pd.read_csv("results/registry.csv")
        pooling = json.loads(reg.set_index("name").loc["roberta_logreg", "params"])["pooling"]
        Z = np.load(f"data/emb_roberta_{pooling}.npy")
    sc = StandardScaler().fit(Z[tr])
    return sc.transform(Z[tr]).astype(np.float32), sc.transform(Z[va]).astype(np.float32), sc.transform(Z[te]).astype(np.float32)


GRID = {"tfidf": [((256,), 0.5), ((256,), 0.2)],            # entrée de 111k dimensions : couche plus étroite
        "w2v": [((512,), 0.5), ((512,), 0.2), ((512, 128), 0.5)],
        "roberta": [((512,), 0.5), ((512,), 0.2), ((512, 128), 0.5)]}
BATCH = {"tfidf": 256, "w2v": 128, "roberta": 128}   # TF-IDF : lots plus grands (coût de la mise à jour des 28 M poids)
reps = ["tfidf", "w2v", "roberta"] if args.rep == "all" else [args.rep]
for rep in reps:
    Xtr, Xva, Xte = representation(rep)
    grid = GRID[rep] if args.hidden is None else [(tuple(int(h) for h in args.hidden.split(",")), args.dropout)]
    rows, best = [], None
    for hidden, dropout in grid:
        net, predict, curves, ep = train_mlp(Xtr, y[tr], Xva, y[va], n_classes, hidden=hidden, dropout=dropout,
                                             lr=1e-3, weight_decay=1e-4, epochs=60, batch_size=BATCH[rep], patience=5, seed=SEED)
        f1 = max(curves["f1_val"])
        rows.append({"rep": rep, "hidden": str(hidden), "dropout": dropout, "best_epoch": ep + 1, "val_macro_f1": f1})
        print(rows[-1], flush=True)
        if best is None or f1 > best[0]:
            best = (f1, hidden, dropout, ep, predict, curves)
    f1, hidden, dropout, ep, predict, curves = best
    name = f"{rep}_mlp" + ("" if args.level == 2 else "_L1")
    label = {"tfidf": "TF-IDF", "w2v": "Word2Vec", "roberta": "RoBERTa (frozen)"}[rep]
    save(name, args.level, label, "mlp_pytorch", {"hidden": hidden, "dropout": dropout, "best_epoch": ep + 1,
         "lr": 1e-3, "weight_decay": 1e-4, "batch": BATCH[rep]}, y[va], predict(Xva), y[te], predict(Xte))
    Path("results/curves").mkdir(parents=True, exist_ok=True)
    json.dump(curves, open(f"results/curves/{name}.json", "w"))
    pd.DataFrame(rows).to_csv(f"results/mlp_grid_{name}.csv", index=False)
