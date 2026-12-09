"""Text preprocessing for TF-IDF and Word2Vec (appendix A.1 of the statement), applied once and cached.

Pipeline (in this order):
1. spaCy tokenization (en_core_web_sm, parser and NER disabled);
2. lowercasing;
3. removal of non-alphabetic tokens (punctuation, numbers), of tokens of 1-2 characters
   and of spaCy's English stopwords;
4. lemmatization (spaCy lemmas).
Document-frequency pruning (min_df, max_df) is done later, in the vectorizer,
fitted on the training set only. This preprocessing learns nothing from the data: applying it to the whole
corpus before the split introduces no leakage.
Output: data/tokens.pkl (list of lists of lemmas, in the order of data/dataset.pkl).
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
print(f"{len(tokens)} documents in {time.time() - t:.0f}s; tokens per document: median {lens.median():.0f}, "
      f"min {lens.min()}, empty documents {(lens == 0).sum()}")
