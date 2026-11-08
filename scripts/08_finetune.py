"""Fine-tuning d'un Transformer pré-entraîné avec Hugging Face Transformers (section 4.3).

Contrairement à 06_contextual.py (Transformer GELÉ, extracteur de features), ici les poids du modèle
sont mis à jour pour la tâche : RobertaForSequenceClassification (tête linéaire sur le token <s>),
entropie croisée, AdamW, Trainer de Hugging Face.

Deux profils :
- --profile colab (configuration de référence, GPU) : tout le train, max_length 512, 3 époques, lr 2e-5,
  meilleure époque choisie sur la validation (macro-F1). C'est ce que demande l'énoncé ; voir
  notebooks/finetune_colab.ipynb.
- --profile cpu (version réduite, exécutable sans GPU) : 6 000 documents du train (stratifiés),
  max_length 256, embeddings et 6 premières couches gelés (les 6 dernières couches et la tête sont
  entraînées), 2 époques, calcul en bfloat16 (AMX) ; validation sur un sous-échantillon aléatoire de 1 000 documents. Résultat à interpréter comme
  une borne basse : il est rapporté comme tel dans le README.
Sorties : results/preds/finetune_<profile>.npz + ligne dans results/registry.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import SEED, load, macro_f1, save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--profile", choices=["cpu", "colab"], default="cpu")
ap.add_argument("--model", default="models/roberta-base-spacy")   # sur Colab : "roberta-base"
args = ap.parse_args()
P = {"cpu": dict(n_train=6000, max_length=256, epochs=2, lr=5e-5, batch=16, freeze_layers=6),
     "colab": dict(n_train=None, max_length=512, epochs=3, lr=2e-5, batch=16, freeze_layers=0)}[args.profile]

from datasets import Dataset  # noqa: E402
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,  # noqa: E402
                          Trainer, TrainingArguments, set_seed)

set_seed(SEED); torch.set_num_threads(2)
df, (tr, va, te), y, le = load(level=2)
texts = df["summary"].astype(str).values
idx_tr = tr
if P["n_train"]:
    idx_tr, _ = train_test_split(tr, train_size=P["n_train"], stratify=y[tr], random_state=SEED)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(le.classes_))
if P["freeze_layers"]:
    for prm in model.roberta.embeddings.parameters():
        prm.requires_grad = False
    for layer in model.roberta.encoder.layer[:P["freeze_layers"]]:
        for prm in layer.parameters():
            prm.requires_grad = False
n_train_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"profil {args.profile} : {len(idx_tr)} documents d'entraînement, paramètres entraînables {n_train_par:,}", flush=True)


def ds(idx):
    d = Dataset.from_dict({"text": list(texts[idx]), "label": [int(v) for v in y[idx]]})
    return d.map(lambda b: tok(b["text"], truncation=True, max_length=P["max_length"]), batched=True, remove_columns=["text"])


def metrics(p):
    pred = p.predictions.argmax(-1)
    return {"macro_f1": macro_f1(p.label_ids, pred), "accuracy": float((pred == p.label_ids).mean())}


# validation pendant l'entraînement : sous-échantillon aléatoire de 1 000 documents (profil cpu) ou tout (colab)
idx_va_monitor = va if args.profile == "colab" else np.sort(np.random.default_rng(SEED).choice(va, 1000, replace=False))
targs = TrainingArguments(f"models/finetune_{args.profile}", num_train_epochs=P["epochs"], learning_rate=P["lr"],
                          per_device_train_batch_size=P["batch"], per_device_eval_batch_size=32, warmup_steps=0.1,
                          weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
                          load_best_model_at_end=True, metric_for_best_model="macro_f1", logging_steps=50,
                          seed=SEED, fp16=torch.cuda.is_available(), bf16=(args.profile == "cpu"), use_cpu=(args.profile == "cpu"), report_to="none")
trainer = Trainer(model=model, args=targs, train_dataset=ds(idx_tr), eval_dataset=ds(idx_va_monitor),
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
t = time.time(); trainer.train(); t_train = time.time() - t
va_eval = va if args.profile == "colab" else idx_va_monitor   # profil cpu : validation réduite (coût)
pred_va = trainer.predict(ds(va_eval)).predictions.argmax(-1)
pred_te_out = trainer.predict(ds(te))
save(f"finetune_{args.profile}", 2, "RoBERTa (fine-tuned)", "transformer_finetune",
     {**P, "model": args.model, "trainable_params": n_train_par}, y[va_eval], pred_va, y[te], pred_te_out.predictions.argmax(-1),
     torch.softmax(torch.tensor(pred_te_out.predictions), -1).numpy(), extra={"train_seconds": round(t_train)})
