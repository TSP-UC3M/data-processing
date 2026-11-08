"""Extension B (analyse courte) : un classifieur entraîné sur les projets anciens marche-t-il sur les récents ?

Partition temporelle (par année de début du projet) :
  train = 2014-2017, validation = 2018, test = 2020-2023 ; 2019 est laissé de côté (année tampon).
Contrôle : partition ALÉATOIRE de mêmes tailles, tirée parmi les mêmes projets (2014-2018 et 2020-2023).
Même protocole des deux côtés : TF-IDF réajusté sur le train de la partition, régression logistique (C choisi
sur la validation de la partition) ; RoBERTa gelé + régression logistique.
On mesure aussi la dérive du vocabulaire (part des tokens du test absents du vocabulaire du train).
Sorties : reports/tables/ext_temporal.md, reports/figures/ext_temporal_*.png, results/ext_temporal.json
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import SEED  # noqa: E402

FIG, TAB = Path("reports/figures"), Path("reports/tables")
df = pd.read_pickle("data/dataset.pkl")
names = pickle.load(open("data/class_names.pkl", "rb"))
docs = np.array([" ".join(t) for t in pickle.load(open("data/tokens.pkl", "rb"))], dtype=object)
Z = np.load("data/emb_roberta_mean.npy")
vcfg = json.load(open("results/tfidf_vectorizer.json"))
year = pd.to_datetime(df["startDate"]).dt.year.values

tr_t = np.where(year <= 2017)[0]; va_t = np.where(year == 2018)[0]; te_t = np.where(year >= 2020)[0]
pool = np.concatenate([tr_t, va_t, te_t])
rng = np.random.default_rng(SEED); perm = rng.permutation(pool)
tr_r, va_r, te_r = perm[:len(tr_t)], perm[len(tr_t):len(tr_t) + len(va_t)], perm[len(tr_t) + len(va_t):]
print("tailles train / val / test :", len(tr_t), len(va_t), len(te_t))


def run(tr, va, te, split):
    le = LabelEncoder().fit(df["y2"].values[tr])
    keep_va, keep_te = np.isin(df["y2"].values[va], le.classes_), np.isin(df["y2"].values[te], le.classes_)
    va, te = va[keep_va], te[keep_te]
    y = {k: le.transform(df["y2"].values[i]) for k, i in (("tr", tr), ("va", va), ("te", te))}
    vec = TfidfVectorizer(min_df=vcfg["min_df"], max_df=vcfg["max_df"], ngram_range=tuple(vcfg["ngram_range"]),
                          sublinear_tf=True, token_pattern=r"(?u)\b\S+\b", dtype=np.float32)
    feats = {"TF-IDF": (vec.fit_transform(docs[tr]), vec.transform(docs[va]), vec.transform(docs[te]))}
    vocab = set(vec.vocabulary_)
    sc = StandardScaler().fit(Z[tr]); feats["RoBERTa (frozen)"] = (sc.transform(Z[tr]), sc.transform(Z[va]), sc.transform(Z[te]))
    out = []
    for rep, (Xtr, Xva, Xte) in feats.items():
        grid = (3, 10, 30) if rep == "TF-IDF" else (0.03, 0.1, 0.3)
        best = max(((f1_score(y["va"], (m := LogisticRegression(C=C, class_weight="balanced", max_iter=3000,
                     random_state=SEED).fit(Xtr, y["tr"])).predict(Xva), average="macro"), C, m) for C in grid), key=lambda r: r[0])
        p = best[2].predict(Xte)
        f1c = f1_score(y["te"], p, average=None, labels=np.arange(len(le.classes_)), zero_division=0)
        out.append({"split": split, "representation": rep, "C": best[1], "test accuracy": round(accuracy_score(y["te"], p), 3),
                    "test macro-F1": round(f1_score(y["te"], p, average="macro"), 3),
                    "_per_class": dict(zip([names[int(c)] for c in le.classes_], f1c))})
        print({k: v for k, v in out[-1].items() if k != "_per_class"}, flush=True)
    unigrams = {t for t in vocab if " " not in t}
    test_tokens = [t for i in te for t in docs[i].split()]
    oov = np.mean([t not in unigrams for t in test_tokens])
    return out, oov


res_t, oov_t = run(tr_t, va_t, te_t, "temporal (train ≤2017, test ≥2020)")
res_r, oov_r = run(tr_r, va_r, te_r, "random (same sizes)")
T = pd.DataFrame([{k: v for k, v in r.items() if k != "_per_class"} for r in res_t + res_r])
T.to_markdown(TAB / "ext_temporal.md", index=False)
print(T.to_string(index=False)); print("OOV unigrammes du test : temporel %.3f, aléatoire %.3f" % (oov_t, oov_r))

# Classes qui se dégradent le plus (TF-IDF)
pc_t, pc_r = res_t[0]["_per_class"], res_r[0]["_per_class"]
d = pd.DataFrame({"random F1": pd.Series(pc_r), "temporal F1": pd.Series(pc_t)}).dropna()
d["drop"] = d["random F1"] - d["temporal F1"]
d.sort_values("drop", ascending=False).round(3).head(10).to_markdown(TAB / "ext_temporal_classes.md")
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(2); w = 0.35
for k, rep in enumerate(["TF-IDF", "RoBERTa (frozen)"]):
    vals = [T[(T["representation"] == rep) & T["split"].str.startswith(s)]["test macro-F1"].iloc[0] for s in ("random", "temporal")]
    ax.bar(x + (k - .5) * w, vals, w, label=rep)
ax.set_xticks(x, ["random split", "temporal split\n(train ≤2017, test ≥2020)"]); ax.set_ylabel("test macro-F1"); ax.legend()
ax.set_title("Does a classifier trained on older projects work on newer ones?")
plt.tight_layout(); plt.savefig(FIG / "ext_temporal.png", dpi=150); plt.close()
# Dérive des labels (distance en variation totale entre distributions de classes) et termes nouveaux
pa = df["y2"].iloc[tr_t].value_counts(normalize=True); pb = df["y2"].iloc[te_t].value_counts(normalize=True)
tv = 0.5 * (pb.reindex(pa.index.union(pb.index)).fillna(0) - pa.reindex(pa.index.union(pb.index)).fillna(0)).abs().sum()
tok = pickle.load(open("data/tokens.pkl", "rb"))
covid = {w: [int(sum(w in set(tok[i]) for i in idx)) for idx in (tr_t, te_t)] for w in ("covid", "coronavirus", "pandemic", "sars")}
print("distance de variation totale des labels :", round(tv, 3), "| documents contenant (train, test) :", covid)
json.dump({"oov_temporal": oov_t, "oov_random": oov_r, "sizes": [len(tr_t), len(va_t), len(te_t)],
           "label_shift_total_variation": tv, "covid_terms_docs_train_test": covid},
          open("results/ext_temporal.json", "w"), indent=1)
