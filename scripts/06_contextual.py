"""Contextual embeddings (frozen RoBERTa-base) + logistic regression, level 2.
Compares the two ways of going from tokens to the document: mean of the tokens ("mean") and <s> vector ("cls").
Requires: scripts/05b_contextual_embeddings.py (data/emb_roberta_{mean,cls}.npy).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import SEED, load, macro_f1, save  # noqa: E402

import argparse  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--emb", default="data/emb_roberta", help="prefix of the embedding files (_mean.npy, _cls.npy)")
ap.add_argument("--name", default="roberta_logreg")
ap.add_argument("--label", default="RoBERTa (frozen)")
args = ap.parse_args()
df, (tr, va, te), y, le = load(level=2)
grid, best = [], None
for pooling in ("mean", "cls"):
    Z = np.load(f"{args.emb}_{pooling}.npy")
    sc = StandardScaler().fit(Z[tr]); Ztr, Zva, Zte = sc.transform(Z[tr]), sc.transform(Z[va]), sc.transform(Z[te])
    for C in (0.003, 0.01, 0.03, 0.1, 0.3):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED).fit(Ztr, y[tr])
        s = macro_f1(y[va], m.predict(Zva))
        grid.append({"pooling": pooling, "C": C, "val_macro_f1": s}); print(grid[-1], flush=True)
        if best is None or s > best[0]:
            best = (s, pooling, C, m, Zva, Zte)
s, pooling, C, m, Zva, Zte = best
save(args.name, 2, args.label, "logreg", {"pooling": pooling, "embeddings": args.emb, "C": C, "class_weight": "balanced"},
     y[va], m.predict(Zva), y[te], m.predict(Zte), m.predict_proba(Zte))
pd.DataFrame(grid).to_csv(f"results/{args.name}_grid.csv", index=False)
