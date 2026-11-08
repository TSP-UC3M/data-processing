"""Extension A : le problème tel qu'il est (multi-label) et la part d'ambiguïté du label.

Questions :
1. Combien coûte la simplification « un seul label » ? Plafond théorique : un modèle qui connaîtrait
   parfaitement les domaines d'un projet, mais pas lequel est « le premier », aurait une accuracy
   attendue de E[1 / nombre de domaines].
2. Label « premier terme » contre label « domaine majoritaire » : combien de labels changent, et
   le classement des représentations en dépend-il ?
3. Classification multi-label : one-vs-rest (une régression logistique par domaine) sur TF-IDF et sur
   RoBERTa ; seuil global choisi sur la validation (micro-F1) ; au moins un domaine prédit par projet.
   Métriques : subset accuracy, Hamming loss, F1 micro / macro / par échantillon.
Même partition train / validation / test que le projet de base.
Sorties : reports/tables/ext_multilabel*.md, reports/figures/ext_multilabel_*.png, results/ext_multilabel.json
"""
import ast
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, hamming_loss  # noqa: E402
from sklearn.multiclass import OneVsRestClassifier  # noqa: E402
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_hierarchy  # noqa: E402
from src.experiment import SEED, load  # noqa: E402

FIG, TAB = Path("reports/figures"), Path("reports/tables")
df, (tr, va, te), y, le = load(level=2)
areas = df["all_y2"].values
out = {}

# ---- 1. Plafond et cardinalité
n_areas = np.array([len(a) for a in areas])
out["mean_areas_per_project"] = float(n_areas.mean())
out["ceiling_expected_accuracy_if_order_unknown_test"] = float(np.mean(1 / n_areas[te]))
print("plafond E[1/n] (test) :", round(out["ceiling_expected_accuracy_if_order_unknown_test"], 3))

# ---- 2. Label majoritaire (domaine de niveau 2 le plus fréquent parmi les termes ; égalité -> le premier)
codes_raw = pd.read_excel("data/projects.xlsx").set_index("projectID").loc[df["projectID"], "euroSciVocCode"].values
path, _ = build_hierarchy(pd.read_excel("data/SciVocCodes.xlsx"))


def majority(cell):
    l2 = [path[c][1] for c in ast.literal_eval(cell) if c in path and len(path[c]) >= 2]
    cnt = Counter(l2); top = max(cnt.values())
    return next(c for c in l2 if cnt[c] == top)


y2_major = np.array([majority(c) for c in codes_raw])
changed = y2_major != df["y2"].values
out["labels_changed_by_majority_rule_%"] = float(100 * changed.mean())
print("labels modifiés par la règle majoritaire :", round(100 * changed.mean(), 1), "%")

# ---- représentations (mêmes que le projet de base)
X = {"TF-IDF": tuple(sparse.load_npz(f"data/tfidf_{n}.npz").tocsr() for n in ("train", "val", "test"))}
Z = np.load("data/emb_roberta_mean.npy"); sc = StandardScaler().fit(Z[tr])
X["RoBERTa (frozen)"] = (sc.transform(Z[tr]), sc.transform(Z[va]), sc.transform(Z[te]))
C_best = {}
reg = pd.read_csv("results/registry.csv").set_index("name")   # C retenus au niveau 2 (régression logistique)
C_best["TF-IDF"] = json.loads(reg.loc["tfidf_logreg", "params"])["C"]
C_best["RoBERTa (frozen)"] = json.loads(reg.loc["roberta_logreg", "params"])["C"]

# single-label : label « premier » vs label « majoritaire »
rows = []
ym = np.array([np.searchsorted(le.classes_, c) if c in set(le.classes_) else -1 for c in y2_major])
for rep, (Xtr, Xva, Xte) in X.items():
    for lab_name, lab in (("first term", y), ("majority area", ym)):
        m = LogisticRegression(C=C_best[rep], class_weight="balanced", max_iter=3000, random_state=SEED).fit(Xtr, lab[tr])
        p = m.predict(Xte)
        rows.append({"representation": rep, "training label": lab_name,
                     "macro-F1 vs first-term label": round(f1_score(y[te], p, average="macro"), 3),
                     "macro-F1 vs majority label": round(f1_score(ym[te], p, average="macro"), 3),
                     "accuracy vs any project area": round(np.mean([le.classes_[k] in a for k, a in zip(p, areas[te])]), 3)})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_markdown(TAB / "ext_label_rule.md", index=False)

# ---- 3. Multi-label
mlb = MultiLabelBinarizer(classes=le.classes_)
Y = mlb.fit_transform([[c for c in a if c in set(le.classes_)] for a in areas])
res = []
for rep, (Xtr, Xva, Xte) in X.items():
    ovr = OneVsRestClassifier(LogisticRegression(C=C_best[rep], solver="liblinear", max_iter=3000, random_state=SEED), n_jobs=1).fit(Xtr, Y[tr])
    Pva, Pte = ovr.predict_proba(Xva), ovr.predict_proba(Xte)

    def decide(P, t):
        D = (P >= t).astype(int)
        D[np.arange(len(P)), P.argmax(1)] = 1          # au moins un domaine par projet
        return D
    ts = np.round(np.arange(0.1, 0.61, 0.025), 3)
    f_val = [f1_score(Y[va], decide(Pva, t), average="micro") for t in ts]
    t = ts[int(np.argmax(f_val))]
    D = decide(Pte, t)
    r = {"representation": rep, "threshold (val)": t,
         "subset accuracy": round(accuracy_score(Y[te], D), 3), "Hamming loss": round(hamming_loss(Y[te], D), 4),
         "micro-F1": round(f1_score(Y[te], D, average="micro"), 3), "macro-F1": round(f1_score(Y[te], D, average="macro", zero_division=0), 3),
         "samples-F1": round(f1_score(Y[te], D, average="samples"), 3),
         "predicted areas / project": round(D.sum(1).mean(), 2), "true areas / project": round(Y[te].sum(1).mean(), 2),
         "top-1 in project areas": round(np.mean(Y[te][np.arange(len(D)), Pte.argmax(1)] == 1), 3)}
    res.append(r); print(r, flush=True)
    plt.plot(ts, f_val, marker="o", label=rep)
plt.axhline(0, lw=0); plt.xlabel("decision threshold"); plt.ylabel("validation micro-F1"); plt.legend(); plt.title("Multi-label: threshold chosen on validation")
plt.tight_layout(); plt.savefig(FIG / "ext_multilabel_threshold.png", dpi=150); plt.close()
pd.DataFrame(res).to_markdown(TAB / "ext_multilabel.md", index=False)
out["multilabel"] = res
json.dump(out, open("results/ext_multilabel.json", "w"), indent=1, default=float)
