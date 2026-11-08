"""Prétraitement du texte pour TF-IDF et Word2Vec (annexe A.1 de l'énoncé), appliqué une fois et mis en cache.

Pipeline (dans cet ordre) :
1. tokenisation spaCy (en_core_web_sm, parser et NER désactivés) ;
2. minuscules ;
3. suppression des tokens non alphabétiques (ponctuation, nombres), des tokens de 1-2 caractères
   et des stopwords anglais de spaCy ;
4. lemmatisation (lemmes spaCy).
L'élagage par fréquence documentaire (min_df, max_df) est fait plus tard, dans le vectoriseur,
ajusté sur le train seulement. Ce prétraitement n'apprend rien des données : l'appliquer à tout le
corpus avant le découpage n'introduit aucune fuite.
Sortie : data/tokens.pkl (liste de listes de lemmes, dans l'ordre de data/dataset.pkl).
"""
import pickle
import time

import pandas as pd
import spacy

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
texts = pd.read_pickle("data/dataset.pkl")["summary"].astype(str).tolist()
t = time.time()
tokens = [[w.lemma_.lower() for w in doc if w.is_alpha and not w.is_stop and len(w) > 2]
          for doc in nlp.pipe(texts, batch_size=256, n_process=1)]
pickle.dump(tokens, open("data/tokens.pkl", "wb"))
lens = pd.Series([len(x) for x in tokens])
print(f"{len(tokens)} documents en {time.time() - t:.0f}s ; tokens par document : médiane {lens.median():.0f}, "
      f"min {lens.min()}, documents vides {(lens == 0).sum()}")
