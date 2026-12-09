"""Word2Vec representation (average of the word vectors) + logistic regression, level 2.

Two variants, compared on validation (appendix A.3 of the statement):
- "trained"   : skip-gram Word2Vec trained on the TRAIN lemmas only (dim 300, window 5,
                min_count 5, 10 epochs). Out-of-vocabulary (OOV) words: ignored.
- "glove"     : pretrained GloVe 300d vectors (Wikipedia + Gigaword, 6 billion tokens), via
                gensim-data. Applied to the same lemmas; OOV words ignored and counted.
For each one: plain mean and IDF-weighted mean (IDF computed on the training set).
A document without any known word gets the zero vector (and we report how many there are).
Vectors are standardized (StandardScaler fitted on train) before the logistic regression.
Outputs: data/w2v_<variant>.npy, results/w2v_grid.csv, results/w2v_oov.json, results/preds/w2v_*.npz
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors, Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import SEED, load, macro_f1, save  # noqa: E402

GLOVE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models/glove-wiki-gigaword-300.gz")
df, (tr, va, te), y, le = load(level=2)
tokens = pickle.load(open("data/tokens.pkl", "rb"))

# IDF of the training set (for the weighted mean)
idf_vec = TfidfVectorizer(analyzer=lambda d: d, min_df=1).fit([tokens[i] for i in tr])
idf = dict(zip(idf_vec.get_feature_names_out(), idf_vec.idf_))
IDF_MAX = float(max(idf.values()))      # weight of words absent from train (the rarest)


def doc_matrix(kv, weighted):
    Z = np.zeros((len(tokens), kv.vector_size), dtype=np.float32)
    n_tok = n_oov = n_empty = 0
    for i, toks in enumerate(tokens):
        known = [t for t in toks if t in kv.key_to_index]
        n_tok += len(toks); n_oov += len(toks) - len(known)
        if not known:
            n_empty += 1
            continue
        w = np.array([idf.get(t, IDF_MAX) for t in known], dtype=np.float32) if weighted else np.ones(len(known), np.float32)
        Z[i] = (w[:, None] * kv[known]).sum(0) / w.sum()
    return Z, {"oov_token_rate": n_oov / n_tok, "empty_documents": n_empty}


t = time.time()
w2v = Word2Vec([tokens[i] for i in tr], vector_size=300, window=5, min_count=5, sg=1, epochs=10,
               workers=2, seed=SEED).wv
print(f"Word2Vec trained: vocabulary of {len(w2v)} words, {time.time() - t:.0f}s", flush=True)
glove = KeyedVectors.load_word2vec_format(GLOVE, binary=False, no_header=False)
print(f"GloVe: vocabulary of {len(glove)} words", flush=True)

grid, oov = [], {}
best = {}
for vname, kv in (("trained", w2v), ("glove", glove)):
    for weighted in (False, True):
        key = f"{vname}_{'idf' if weighted else 'mean'}"
        Z, stats = doc_matrix(kv, weighted); oov[key] = stats
        np.save(f"data/w2v_{key}.npy", Z)
        sc = StandardScaler().fit(Z[tr]); Ztr, Zva, Zte = sc.transform(Z[tr]), sc.transform(Z[va]), sc.transform(Z[te])
        for C in (0.003, 0.01, 0.03, 0.1, 0.3):
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED).fit(Ztr, y[tr])
            s = macro_f1(y[va], m.predict(Zva))
            grid.append({"variant": key, "C": C, "val_macro_f1": s, **stats}); print(grid[-1], flush=True)
            if vname not in best or s > best[vname][0]:
                best[vname] = (s, key, C, m, Zva, Zte)

for vname, (s, key, C, m, Zva, Zte) in best.items():
    save(f"w2v_{vname}_logreg", 2, f"Word2Vec ({vname})", "logreg",
         {"variant": key, "C": C, "class_weight": "balanced"}, y[va], m.predict(Zva), y[te], m.predict(Zte),
         m.predict_proba(Zte), extra=oov[key])
pd.DataFrame(grid).to_csv("results/w2v_grid.csv", index=False)
json.dump(oov, open("results/w2v_oov.json", "w"), indent=1)
