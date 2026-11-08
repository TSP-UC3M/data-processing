"""Représentation TF-IDF + modèles scikit-learn (régression logistique, SVM linéaire), niveau 2.

Protocole : vectoriseur ajusté sur le TRAIN ; réglages du vectoriseur puis hyperparamètres des modèles
choisis sur la VALIDATION (macro-F1) ; le test n'est évalué qu'une fois, pour les configurations retenues.
Sorties : results/preds/tfidf_*.npz, results/registry.csv, results/tfidf_grid.csv,
          data/tfidf_{train,val,test}.npz (matrices réutilisées par le MLP), reports/tables/tfidf_top_terms.md
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import SEED, load, macro_f1, save  # noqa: E402

df, (tr, va, te), y, le = load(level=2)
docs = np.array([" ".join(t) for t in pickle.load(open("data/tokens.pkl", "rb"))], dtype=object)
grid_log = []


def vectorize(min_df, max_df, ngram):
    vec = TfidfVectorizer(min_df=min_df, max_df=max_df, ngram_range=ngram, sublinear_tf=True,
                          token_pattern=r"(?u)\b\S+\b", dtype=np.float32)
    return vec, vec.fit_transform(docs[tr]), vec.transform(docs[va]), vec.transform(docs[te])


# 1. Réglage du vectoriseur (modèle fixe : SVM linéaire, C = 0.1, rapide)
best = None
for min_df, max_df, ngram in [(5, 0.5, (1, 1)), (2, 0.5, (1, 1)), (10, 0.5, (1, 1)), (5, 0.2, (1, 1)), (5, 0.5, (1, 2))]:
    t = time.time()
    vec, Xtr, Xva, Xte = vectorize(min_df, max_df, ngram)
    f1 = macro_f1(y[va], LinearSVC(C=0.1, class_weight="balanced", random_state=SEED).fit(Xtr, y[tr]).predict(Xva))
    row = {"stage": "vectorizer", "min_df": min_df, "max_df": max_df, "ngram": str(ngram),
           "vocab": len(vec.vocabulary_), "val_macro_f1": f1, "sec": round(time.time() - t)}
    grid_log.append(row); print(row, flush=True)
    if best is None or f1 > best[0]:
        best = (f1, (min_df, max_df, ngram), vec, Xtr, Xva, Xte)
f1, cfg, vec, Xtr, Xva, Xte = best
print("vectoriseur retenu :", cfg, "| vocabulaire", len(vec.vocabulary_), "| densité %.4f" % (Xtr.nnz / np.prod(Xtr.shape)))
for n, X in (("train", Xtr), ("val", Xva), ("test", Xte)):
    sparse.save_npz(f"data/tfidf_{n}.npz", X)
json.dump({"min_df": cfg[0], "max_df": cfg[1], "ngram_range": cfg[2], "vocab": len(vec.vocabulary_)},
          open("results/tfidf_vectorizer.json", "w"))

# 2. Hyperparamètres des modèles sur ce vectoriseur
models = {
    "logreg": (lambda C, cw: LogisticRegression(C=C, class_weight=cw, max_iter=3000, random_state=SEED),
               [(C, cw) for C in (3, 10, 30, 100) for cw in ("balanced", None)]),
    "linsvm": (lambda C, cw: LinearSVC(C=C, class_weight=cw, random_state=SEED),
               [(C, cw) for C in (0.03, 0.1, 0.3, 1) for cw in ("balanced", None)]),
}
for mname, (make, grid) in models.items():
    scores = []
    for C, cw in grid:
        t = time.time()
        m = make(C, cw).fit(Xtr, y[tr])
        s = macro_f1(y[va], m.predict(Xva)); scores.append((s, C, cw, m))
        grid_log.append({"stage": mname, "C": C, "class_weight": str(cw), "val_macro_f1": s, "sec": round(time.time() - t)})
        print(grid_log[-1], flush=True)
    s, C, cw, m = max(scores, key=lambda r: r[0])
    proba = m.predict_proba(Xte) if hasattr(m, "predict_proba") else None
    save(f"tfidf_{mname}", 2, "TF-IDF", mname, {"C": C, "class_weight": cw, "vectorizer": cfg},
         y[va], m.predict(Xva), y[te], m.predict(Xte), proba)
    if mname == "logreg":   # termes les plus influents par classe (pour l'analyse et l'extension)
        terms = np.array(vec.get_feature_names_out())
        names = pickle.load(open("data/class_names.pkl", "rb")) if Path("data/class_names.pkl").exists() else {}
        rows = [(names.get(int(c), str(c)), ", ".join(terms[np.argsort(m.coef_[k])[::-1][:12]]))
                for k, c in enumerate(le.classes_)]
        Path("reports/tables").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["class", "top terms (logistic regression weights)"]).to_markdown(
            "reports/tables/tfidf_top_terms.md", index=False)
        pickle.dump(m, open("results/tfidf_logreg_model.pkl", "wb"))
        pickle.dump(vec, open("results/tfidf_vectorizer.pkl", "wb"))

pd.DataFrame(grid_log).to_csv("results/tfidf_grid.csv", index=False)
