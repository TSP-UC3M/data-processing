# Contribution statement

| Member | Contributions |
|---|---|
| Séléné COLLE CONTE | All parts of the project, jointly with the other members (see below) |
| Ferdinand LACROIX | All parts of the project, jointly with the other members (see below) |
| Elio BONNENFANT | All parts of the project, jointly with the other members (see below) |

The three members worked together on every part of the project, in shared working sessions, without
splitting the tasks between them:

* label construction, train / validation / test split and exploratory analysis (`src/data.py`, `scripts/02_eda.py`);
* text preprocessing, TF-IDF and Word2Vec representations (`scripts/03`-`05`);
* frozen RoBERTa embeddings, PyTorch MLP and Transformer fine-tuning on Colab (`scripts/00`, `05b`-`08`, `notebooks/`);
* evaluation, level-1 experiments and error analysis (`scripts/09`, `10`);
* extension: multi-label analysis and temporal drift (`scripts/11`, `12`);
* report (`README.md`), slides and presentation.

All commits were pushed from Ferdinand LACROIX's account, which is why the Git history shows a single author.