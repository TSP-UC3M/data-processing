"""Niveau 1 (6 classes, section 4.4) : on refait, au niveau 1, la MEILLEURE configuration de chaque
représentation (choisie sur la validation au niveau 2), avec exactement les mêmes hyperparamètres,
puis on regarde si le classement des trois représentations change avec la granularité.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import SEED, load, save  # noqa: E402
from src.models import train_mlp  # noqa: E402

df, (tr, va, te), y1, le1 = load(level=1)
reg = pd.read_csv("results/registry.csv")
reg2 = reg[(reg["level"] == 2) & (reg["model"] != "transformer_finetune")].copy()
reg2["rep"] = reg2["representation"].str.split(" ").str[0]          # TF-IDF / Word2Vec / RoBERTa


def features(row):
    p = json.loads(row["params"])
    if row["rep"] == "TF-IDF":
        return tuple(sparse.load_npz(f"data/tfidf_{n}.npz").tocsr() for n in ("train", "val", "test"))
    if row["rep"] == "Word2Vec":
        variant = p.get("variant") or json.loads(reg.set_index("name").loc["w2v_trained_logreg", "params"])["variant"]
        if row["model"] == "mlp_pytorch":   # le MLP utilise la meilleure variante Word2Vec (voir 07_mlp.py)
            r = reg[reg["representation"].str.startswith("Word2Vec") & (reg["model"] == "logreg")].sort_values("val_macro_f1").iloc[-1]
            variant = json.loads(r["params"])["variant"]
        Z = np.load(f"data/w2v_{variant}.npy")
    else:
        pooling = json.loads(reg.set_index("name").loc["roberta_logreg", "params"])["pooling"]
        Z = np.load(f"data/emb_roberta_{pooling}.npy")
    sc = StandardScaler().fit(Z[tr])
    return sc.transform(Z[tr]).astype(np.float32), sc.transform(Z[va]).astype(np.float32), sc.transform(Z[te]).astype(np.float32)


for rep, g in reg2.groupby("rep"):
    row = g.sort_values("val_macro_f1").iloc[-1]
    p = json.loads(row["params"]); Xtr, Xva, Xte = features(row)
    print(rep, "-> meilleure configuration niveau 2 :", row["name"], p, flush=True)
    if row["model"] == "mlp_pytorch":
        _, predict, curves, ep = train_mlp(Xtr, y1[tr], Xva, y1[va], len(le1.classes_), hidden=tuple(p["hidden"]),
                                           dropout=p["dropout"], lr=p["lr"], weight_decay=p["weight_decay"],
                                           epochs=60, batch_size=p["batch"], patience=5, seed=SEED)
        pv, pt = predict(Xva), predict(Xte)
    else:
        M = LogisticRegression(C=p["C"], class_weight=p["class_weight"], max_iter=3000, random_state=SEED) \
            if row["model"] == "logreg" else LinearSVC(C=p["C"], class_weight=p["class_weight"], random_state=SEED)
        M.fit(Xtr, y1[tr]); pv, pt = M.predict(Xva), M.predict(Xte)
    save(row["name"] + "_L1", 1, row["representation"], row["model"], {**p, "from_level2_config": row["name"]},
         y1[va], pv, y1[te], pt)
