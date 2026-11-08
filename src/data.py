"""Chargement de CORDIS H2020 et construction des cibles EuroSciVoc (niveaux 1 et 2).

Règles de l'énoncé (section 3) :
- cible = ancêtre de niveau 2 de chaque terme EuroSciVoc ;
- un seul label par projet : le PREMIER code de la liste qui atteint le niveau 2 ;
- les projets sans cible valide sont écartés (point de contrôle annoncé : environ 90.31 % gardés).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Le fichier projects.xlsx n'est PAS dans le dépôt : chemin local via variable d'environnement.
DATA_DIR = Path(os.environ.get("CORDIS_DATA_DIR", "data"))
SEED = 42


def load_raw(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    projects = pd.read_excel(data_dir / "projects.xlsx")
    scivoc = pd.read_excel(data_dir / "SciVocCodes.xlsx")
    return projects, scivoc


def build_hierarchy(scivoc: pd.DataFrame) -> tuple[dict[int, list[int]], dict[int, str]]:
    """code -> chemin de codes depuis la racine (ex. 341 -> [23, 49, 341]) ; code -> titre."""
    sc = scivoc.dropna(subset=["code"]).copy()          # 3 lignes du fichier n'ont pas de code
    sc["code"] = sc["code"].astype(int)
    path = {r.code: [int(p) for p in str(r.full_code).strip("/").split("/")] for r in sc.itertuples()}
    title = dict(zip(sc["code"], sc["title"]))
    # les codes de niveau 1 et 2 apparaissent aussi comme lignes : on complète les titres
    for p in path.values():
        for c in p:
            title.setdefault(c, str(c))
    return path, title


def parse_codes(cell) -> list[int]:
    """'[155, 56306972, 325]' -> [155, 56306972, 325] ; NaN -> []."""
    if pd.isna(cell):
        return []
    try:
        return [int(c) for c in ast.literal_eval(str(cell))]
    except (ValueError, SyntaxError):
        return []


def first_ancestor(codes: list[int], path: dict[int, list[int]], level: int) -> float:
    """Ancêtre de niveau `level` du premier code qui atteint ce niveau (NaN sinon)."""
    for c in codes:
        p = path.get(c)
        if p is not None and len(p) >= level:
            return p[level - 1]
    return np.nan


def build_dataset(projects: pd.DataFrame, scivoc: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, str]]:
    path, title = build_hierarchy(scivoc)
    codes = projects["euroSciVocCode"].map(parse_codes)
    df = projects.copy()
    df["y2"] = codes.map(lambda l: first_ancestor(l, path, 2))
    # niveau 1 = racine de l'ancêtre de niveau 2 choisi (cohérent avec la cible principale)
    df["y1"] = df["y2"].map(lambda c: path[int(c)][0] if pd.notna(c) else np.nan)
    # pour l'analyse des confusions (Section 4.4) : TOUS les ancêtres de niveau 2 du projet
    df["all_y2"] = codes.map(lambda l: sorted({path[c][1] for c in l if c in path and len(path[c]) >= 2}))
    kept = df["y2"].notna()
    print(f"Projets gardés : {kept.sum()} / {len(df)} ({100 * kept.mean():.2f} %)")
    df = df[kept].reset_index(drop=True)
    df["y2"] = df["y2"].astype(int)
    df["y1"] = df["y1"].astype(int)
    return df, title


def split(df: pd.DataFrame, test_size=0.15, val_size=0.15, seed=SEED):
    """Train / validation / test stratifiés sur y2. Renvoie trois tableaux d'indices."""
    idx = np.arange(len(df))
    idx_trval, idx_test = train_test_split(idx, test_size=test_size, stratify=df["y2"], random_state=seed)
    rel = val_size / (1 - test_size)
    idx_train, idx_val = train_test_split(idx_trval, test_size=rel, stratify=df["y2"].iloc[idx_trval],
                                          random_state=seed)
    return idx_train, idx_val, idx_test


if __name__ == "__main__":
    projects, scivoc = load_raw()
    df, title = build_dataset(projects, scivoc)
    tr, va, te = split(df)
    print("classes niveau 2 :", df["y2"].nunique(), "| niveau 1 :", df["y1"].nunique())
    print("tailles train / val / test :", len(tr), len(va), len(te))
    maj = df["y2"].iloc[tr].value_counts(normalize=True)
    print(f"baseline classe majoritaire : {maj.iloc[0]:.3f} ({title[maj.index[0]]})")
    Path("data").mkdir(exist_ok=True)
    np.savez("data/split_indices.npz", train=tr, val=va, test=te)    # partition figée = reproductible
    df.to_pickle("data/dataset.pkl")
    import pickle
    pickle.dump(title, open("data/class_names.pkl", "wb"))   # code -> nom de la catégorie
