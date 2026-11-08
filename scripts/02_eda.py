"""Analyse exploratoire (section 4.1), avant tout traitement de langage.

Sorties (reports/) : tables/variables.md, tables/target_level2.md, tables/target_level1.md,
tables/examples_by_class.md, tables/eda_summary.json ; figures/class_distribution.png,
figures/basic_stats.png, figures/top_terms.png, figures/wordcloud.png.
Prérequis : py src/data.py (et py scripts/03_preprocess.py pour les termes fréquents).
"""
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG, TAB = Path("reports/figures"), Path("reports/tables")
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
raw = pd.read_excel("data/projects.xlsx")
df = pd.read_pickle("data/dataset.pkl")
names = pickle.load(open("data/class_names.pkl", "rb"))
s = np.load("data/split_indices.npz")
tr = s["train"]

# 1. Description générale du fichier brut
desc = pd.DataFrame({"type": raw.dtypes.astype(str), "missing": raw.isna().sum(),
                     "missing %": (100 * raw.isna().mean()).round(1),
                     "example": [str(raw[c].dropna().iloc[0])[:45] for c in raw.columns]})
desc.to_markdown(TAB / "variables.md")

# 2. Cible
n_codes = raw["euroSciVocCode"].fillna("[]").map(lambda c: len(re.findall(r"\d+", str(c))))
summary = {"projects": len(raw), "variables": raw.shape[1], "projects_without_code": int((n_codes == 0).sum()),
           "projects_kept": len(df), "kept_%": round(100 * len(df) / len(raw), 2),
           "classes_level2": int(df["y2"].nunique()), "classes_level1": int(df["y1"].nunique()),
           "single_level2_area_%": round(100 * (df["all_y2"].map(len) == 1).mean(), 1),
           "mean_level2_areas_per_project": round(df["all_y2"].map(len).mean(), 2)}
for lvl in (2, 1):
    vc = df[f"y{lvl}"].map(names).value_counts()
    t = pd.DataFrame({"projects": vc, "%": (100 * vc / len(df)).round(2)})
    t.to_markdown(TAB / f"target_level{lvl}.md")
    maj = df[f"y{lvl}"].iloc[tr].value_counts(normalize=True)
    summary[f"majority_baseline_accuracy_level{lvl}"] = round(float(maj.iloc[0]), 3)
    summary[f"imbalance_ratio_level{lvl}"] = round(float(vc.iloc[0] / vc.iloc[-1]), 1)
json.dump(summary, open(TAB / "eda_summary.json", "w"), indent=1)
print(summary)

vc = df["y2"].map(names).value_counts()
roots = df.groupby(df["y2"].map(names))["y1"].first().map(names)
colors = {r: c for r, c in zip(sorted(roots.unique()), plt.cm.tab10.colors)}
fig, ax = plt.subplots(figsize=(8, 10))
ax.barh(vc.index, vc.values, color=[colors[roots[n]] for n in vc.index]); ax.set_xscale("log"); ax.invert_yaxis()
ax.set_xlabel("projects (log scale)")
ax.set_title(f"Level-2 target: {len(vc)} classes\n(majority class = {100 * vc.iloc[0] / len(df):.1f} %)")
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=c, label=r) for r, c in colors.items()], fontsize=7, loc="lower right", title="level-1 root"); plt.tight_layout(); plt.savefig(FIG / "class_distribution.png", dpi=150); plt.close()

# 3. Statistiques simples
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
df["summary"].str.split().map(len).plot.hist(bins=60, ax=axs[0], color="#3b82c4"); axs[0].set_title("summary length (words)")
pd.to_datetime(df["startDate"]).dt.year.value_counts().sort_index().plot.bar(ax=axs[1], color="#3b82c4"); axs[1].set_title("projects per start year")
df["coordinatorCountry"].value_counts().head(15).plot.bar(ax=axs[2], color="#3b82c4"); axs[2].set_title("top-15 coordinating countries")
plt.tight_layout(); plt.savefig(FIG / "basic_stats.png", dpi=150); plt.close()

# 4. Analyse préliminaire du texte (sur les lemmes de 03_preprocess.py)
tokens = pickle.load(open("data/tokens.pkl", "rb"))
cnt = Counter(t for d in tokens for t in d)
dfreq = Counter(t for d in tokens for t in set(d))
top = pd.DataFrame(cnt.most_common(30), columns=["term", "count"])
top["% of documents"] = [round(100 * dfreq[t] / len(tokens), 1) for t in top["term"]]
top.to_markdown(TAB / "top_terms.md", index=False)
ax = top.set_index("term")["count"].plot.barh(figsize=(6, 8), color="#e07b1a"); ax.invert_yaxis()
plt.title("30 most frequent lemmas (after stopword removal)"); plt.tight_layout(); plt.savefig(FIG / "top_terms.png", dpi=150); plt.close()
from wordcloud import WordCloud  # noqa: E402
WordCloud(width=1400, height=700, background_color="white", random_state=0).generate_from_frequencies(cnt).to_file(FIG / "wordcloud.png")

# Exemples par classe (un par racine, début du résumé)
ex = df.groupby("y1").head(1)
pd.DataFrame({"level 1": ex["y1"].map(names), "level 2 (label)": ex["y2"].map(names), "title": ex["title"].str[:70],
              "summary (start)": ex["summary"].str[:160] + "…"}).to_markdown(TAB / "examples_by_class.md", index=False)
print("EDA terminée")
