"""Évaluation comparative (section 4.4) à partir des prédictions sauvegardées (results/preds).

Produit, dans reports/ :
- tables/results_level2.md, results_level1.md : accuracy, macro-F1 avec IC 95 % (bootstrap), weighted-F1 ;
- tables/paired_vs_best.md : différence de macro-F1 avec le meilleur modèle, IC 95 % apparié ;
- tables/per_class_best.md : précision / rappel / F1 par classe de la meilleure configuration ;
- tables/error_analysis.md : ambiguïté du label, confusions entre classes sœurs ;
- figures/ : comparaison des modèles, matrice de confusion, F1 par classe, courbes.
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import load  # noqa: E402

FIG, TAB = Path("reports/figures"), Path("reports/tables")
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
B = 1000
rng = np.random.default_rng(0)
names = pickle.load(open("data/class_names.pkl", "rb"))
reg = pd.read_csv("results/registry.csv")
LABEL = {"logreg": "Logistic regression", "linsvm": "Linear SVM", "mlp_pytorch": "MLP (PyTorch)",
         "transformer_finetune": "Fine-tuned Transformer"}


def boot_idx(n):
    return [rng.integers(0, n, n) for _ in range(B)]


def table(level):
    df, (tr, va, te), y, le = load(level)
    yt = y[te]; idx = boot_idx(len(te))
    rows, preds = [], {}
    maj = np.full(len(te), np.bincount(y[tr]).argmax())
    preds["baseline (majority class)"] = maj
    for r in reg[reg["level"] == level].itertuples():
        p = np.load(f"results/preds/{r.name}.npz")["pred_test"]
        preds[r.name] = p
    for name, p in preds.items():
        f1s = [f1_score(yt[i], p[i], average="macro") for i in idx]
        r = reg.set_index("name").loc[name] if name in set(reg["name"]) else None
        rows.append({"name": name,
                     "representation": r["representation"] if r is not None else "-",
                     "model": LABEL.get(r["model"], r["model"]) if r is not None else "Majority class",
                     "val macro-F1": round(r["val_macro_f1"], 3) if r is not None else np.nan,
                     "test accuracy": round(accuracy_score(yt, p), 3),
                     "test macro-F1": round(f1_score(yt, p, average="macro"), 3),
                     "95% CI": f"[{np.percentile(f1s, 2.5):.3f}, {np.percentile(f1s, 97.5):.3f}]",
                     "weighted-F1": round(f1_score(yt, p, average="weighted"), 3)})
    T = pd.DataFrame(rows).sort_values("test macro-F1", ascending=False)
    # meilleure configuration choisie sur la VALIDATION (pas sur le test)
    best = T.dropna(subset=["val macro-F1"]).sort_values("val macro-F1").iloc[-1]["name"]
    pb = preds[best]; paired = []
    for name, p in preds.items():
        d = [f1_score(yt[i], pb[i], average="macro") - f1_score(yt[i], p[i], average="macro") for i in idx]
        lo, hi = np.percentile(d, [2.5, 97.5])
        paired.append({"name": name, "Δ macro-F1 (best − model)": round(np.mean(d), 3),
                       "95% CI": f"[{lo:.3f}, {hi:.3f}]", "significant": "yes" if lo > 0 or hi < 0 else "no"})
    return T, pd.DataFrame(paired), best, preds, (df, tr, va, te, y, le)


T2, P2, best2, preds2, (df, tr, va, te, y, le) = table(2)
T2.to_markdown(TAB / "results_level2.md", index=False)
P2[P2["name"] != best2].to_markdown(TAB / "paired_vs_best_level2.md", index=False)
print(T2.to_string(index=False)); print("meilleure configuration (validation) :", best2); print(P2.to_string(index=False))

# Figure : comparaison représentations x modèles
T = T2[T2["name"] != "baseline (majority class)"].copy()
lo = T["95% CI"].str.extract(r"\[(.*), (.*)\]").astype(float)
fig, ax = plt.subplots(figsize=(9, 0.45 * len(T) + 1.5))
lab = T["representation"] + " · " + T["model"]
ax.barh(lab, T["test macro-F1"], xerr=[T["test macro-F1"] - lo[0], lo[1] - T["test macro-F1"]], color="#3b82c4", capsize=3)
ax.invert_yaxis(); ax.set_xlabel("test macro-F1 (95% bootstrap CI)"); ax.set_title("Level 2 (39 classes)")
plt.tight_layout(); plt.savefig(FIG / "comparison_level2.png", dpi=150); plt.close()

# Matrice de confusion et détail par classe de la meilleure configuration
yt, pb = y[te], preds2[best2]
codes = le.classes_
parent = {int(c): int(p) for c, p in zip(df["y2"], df["y1"])}
order = sorted(range(len(codes)), key=lambda k: (parent[int(codes[k])], names.get(int(codes[k]), "")))
cm = confusion_matrix(yt, pb, labels=order, normalize="true")
fig, ax = plt.subplots(figsize=(13, 12))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
lbl = [names.get(int(codes[k]), str(codes[k]))[:32] for k in order]
ax.set_xticks(range(len(order)), lbl, rotation=90, fontsize=7); ax.set_yticks(range(len(order)), lbl, fontsize=7)
roots = [parent[int(codes[k])] for k in order]
for i in range(1, len(roots)):
    if roots[i] != roots[i - 1]:
        ax.axhline(i - .5, color="r", lw=.8); ax.axvline(i - .5, color="r", lw=.8)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Confusion matrix (row-normalized) · {best2}\nred lines: level-1 roots")
plt.colorbar(im, fraction=0.03); plt.tight_layout(); plt.savefig(FIG / "confusion_best.png", dpi=150); plt.close()
rep = classification_report(yt, pb, output_dict=True, zero_division=0)
pc = pd.DataFrame([{"class": names.get(int(codes[k]), str(codes[k])), "root": names.get(parent[int(codes[k])], ""),
                    "support": int(rep[str(k)]["support"]), "precision": round(rep[str(k)]["precision"], 3),
                    "recall": round(rep[str(k)]["recall"], 3), "F1": round(rep[str(k)]["f1-score"], 3)}
                   for k in range(len(codes)) if str(k) in rep]).sort_values("support", ascending=False)
pc.to_markdown(TAB / "per_class_best.md", index=False)
fig, ax = plt.subplots(figsize=(8, 10)); s = pc.sort_values("F1")
ax.barh(s["class"].str[:40], s["F1"], color="#2faa55"); ax.set_xlabel("test F1"); ax.set_title(f"Per-class F1 · {best2}")
for i, (f, n) in enumerate(zip(s["F1"], s["support"])):
    ax.text(f + .01, i, str(n), va="center", fontsize=6)
plt.tight_layout(); plt.savefig(FIG / "per_class_f1_best.png", dpi=150); plt.close()

# Analyse des erreurs : ambiguïté du label et classes sœurs (pour chaque modèle)
all_y2 = df["all_y2"].values[te]
ea = []
for name, p in preds2.items():
    pc_codes = codes[p]; tc = codes[yt]; err = p != yt
    other = np.array([c in s for c, s in zip(pc_codes, all_y2)])
    sib = np.array([parent[int(a)] == parent[int(b)] for a, b in zip(pc_codes, tc)])
    ea.append({"name": name, "error rate": round(err.mean(), 3),
               "errors = another level-2 area of the project": f"{100 * (err & other).sum() / max(err.sum(), 1):.1f} %",
               "errors between siblings (same root)": f"{100 * (err & sib).sum() / max(err.sum(), 1):.1f} %",
               "errors to an unrelated root": f"{100 * (err & ~sib).sum() / max(err.sum(), 1):.1f} %",
               "accuracy if any project area is accepted": round(np.mean(~err | other), 3)})
pd.DataFrame(ea).to_markdown(TAB / "error_analysis.md", index=False)
print(pd.DataFrame(ea).to_string(index=False))

# Pires confusions de la meilleure configuration
cmc = confusion_matrix(yt, pb)
np.fill_diagonal(cmc, 0)
top = np.dstack(np.unravel_index(np.argsort(cmc.ravel())[::-1][:12], cmc.shape))[0]
pd.DataFrame([{"true": names.get(int(codes[i])), "predicted": names.get(int(codes[j])), "count": int(cmc[i, j]),
               "same root": "yes" if parent[int(codes[i])] == parent[int(codes[j])] else "no"} for i, j in top]
             ).to_markdown(TAB / "top_confusions_best.md", index=False)

# Niveau 1
if (reg["level"] == 1).any():
    T1, P1, best1, preds1, (df1, _, _, te1, y1, le1) = table(1)
    # ajout : prédictions de niveau 2 ramenées à leur racine (le modèle de niveau 2 fait-il mieux ?)
    rows = []
    for name in reg[reg["level"] == 2]["name"]:
        p2 = np.load(f"results/preds/{name}.npz")["pred_test"]
        root = le1.transform([parent[int(c)] for c in codes[p2]])
        rows.append({"name": name + " → root", "test macro-F1 (level 1)": round(f1_score(y1[te1], root, average="macro"), 3),
                     "test accuracy (level 1)": round(accuracy_score(y1[te1], root), 3)})
    T1.to_markdown(TAB / "results_level1.md", index=False)
    P1[P1["name"] != best1].to_markdown(TAB / "paired_vs_best_level1.md", index=False)
    pd.DataFrame(rows).to_markdown(TAB / "level2_mapped_to_level1.md", index=False)
    print(T1.to_string(index=False)); print(pd.DataFrame(rows).to_string(index=False))
    # classement des représentations aux deux niveaux (meilleur modèle de chaque représentation, choisi sur validation)
    def ranking(T):
        T = T.dropna(subset=["val macro-F1"]).copy()
        T = T[T["model"] != "Fine-tuned Transformer"]          # les trois représentations, à modèle comparable
        T["rep"] = T["representation"].str.replace(r" \(.*", "", regex=True).replace({"RoBERTa": "RoBERTa"})
        return T.sort_values("val macro-F1").groupby("rep").tail(1).sort_values("test macro-F1", ascending=False)[
            ["rep", "name", "test macro-F1", "95% CI"]]
    r2, r1 = ranking(T2), ranking(T1)
    r2.to_markdown(TAB / "ranking_level2.md", index=False); r1.to_markdown(TAB / "ranking_level1.md", index=False)
    print(r2.to_string(index=False)); print(r1.to_string(index=False))

# Courbes du MLP
for f in sorted(Path("results/curves").glob("*.json")):
    c = json.load(open(f))
    fig, ax1 = plt.subplots(figsize=(6, 3.5)); ax1.plot(c["loss"], "b-", label="train loss"); ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss", color="b")
    ax2 = ax1.twinx(); ax2.plot(c["f1_val"], "r-", label="val macro-F1"); ax2.set_ylabel("val macro-F1", color="r")
    ax1.axvline(int(np.argmax(c["f1_val"])), color="k", ls="--", lw=.8); ax1.set_title(f.stem + " (dashed: kept epoch)")
    plt.tight_layout(); plt.savefig(FIG / f"curve_{f.stem}.png", dpi=130); plt.close()
