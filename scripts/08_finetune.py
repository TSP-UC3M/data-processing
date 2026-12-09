"""Fine-tuning of a pretrained Transformer with Hugging Face Transformers (section 4.3).

Unlike 06_contextual.py (FROZEN Transformer, feature extractor), here the weights of the model
are updated for the task: RobertaForSequenceClassification (linear head on the <s> token),
cross-entropy, AdamW, Hugging Face Trainer.

Two profiles:
- --profile colab (reference configuration, GPU): all training documents, max_length 512, 3 epochs, lr 2e-5,
  best epoch chosen on validation (macro-F1). This is what the statement asks for; see
  notebooks/transformers_colab.ipynb.
- --profile cpu (reduced version, runs without a GPU): 6,000 training documents (stratified),
  max_length 256, embeddings and first 6 layers frozen (the last 6 layers and the head are
  trained), 2 epochs, bfloat16 computation (AMX); validation on a random subsample of 1,000 documents. The result
  is to be read as a lower bound: it is reported as such in the README.
Outputs: results/preds/finetune_<profile>.npz + one row in results/registry.csv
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
ap.add_argument("--model", default="models/roberta-base-spacy")   # on Colab: "roberta-base"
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
print(f"profile {args.profile}: {len(idx_tr)} training documents, trainable parameters {n_train_par:,}", flush=True)


def ds(idx):
    d = Dataset.from_dict({"text": list(texts[idx]), "label": [int(v) for v in y[idx]]})
    return d.map(lambda b: tok(b["text"], truncation=True, max_length=P["max_length"]), batched=True, remove_columns=["text"])


def metrics(p):
    pred = p.predictions.argmax(-1)
    return {"macro_f1": macro_f1(p.label_ids, pred), "accuracy": float((pred == p.label_ids).mean())}


# validation during training: random subsample of 1,000 documents (cpu profile) or all of it (colab)
idx_va_monitor = va if args.profile == "colab" else np.sort(np.random.default_rng(SEED).choice(va, 1000, replace=False))
targs = TrainingArguments(f"models/finetune_{args.profile}", num_train_epochs=P["epochs"], learning_rate=P["lr"],
                          per_device_train_batch_size=P["batch"], per_device_eval_batch_size=32, warmup_steps=0.1,
                          weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
                          load_best_model_at_end=True, metric_for_best_model="macro_f1", logging_steps=50,
                          seed=SEED, fp16=torch.cuda.is_available(), bf16=(args.profile == "cpu"), use_cpu=(args.profile == "cpu"), report_to="none")
trainer = Trainer(model=model, args=targs, train_dataset=ds(idx_tr), eval_dataset=ds(idx_va_monitor),
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
t = time.time(); trainer.train(); t_train = time.time() - t
va_eval = va if args.profile == "colab" else idx_va_monitor   # cpu profile: reduced validation (cost)
pred_va = trainer.predict(ds(va_eval)).predictions.argmax(-1)
pred_te_out = trainer.predict(ds(te))
save(f"finetune_{args.profile}", 2, "RoBERTa (fine-tuned)", "transformer_finetune",
     {**P, "model": args.model, "trainable_params": n_train_par}, y[va_eval], pred_va, y[te], pred_te_out.predictions.argmax(-1),
     torch.softmax(torch.tensor(pred_te_out.predictions), -1).numpy(), extra={"train_seconds": round(t_train)})
