"""Embeddings contextuels (section 4.2, 3e représentation) : Transformer encodeur GELÉ.

- Texte brut (aucun prétraitement), un vecteur par document.
- Token -> document : moyenne des états cachés de la dernière couche sur les vrais tokens
  (masque d'attention ; <s> et </s> inclus), et aussi le vecteur <s> (équivalent [CLS]) pour comparaison.
- Résumés de plus de 512 tokens (0,15 % du corpus) : fenêtres de 512 tokens qui se chevauchent
  (stride 128), un embedding par fenêtre, puis moyenne des fenêtres du document.
- Précision : fp32, ou bfloat16 (--bf16, CPU avec AMX). Dans ce dépôt, les 10 premiers blocs ont été
  calculés en fp32 et les suivants en bf16 (cosinus moyen-pooling >= 0.9999 entre les deux sur un échantillon).
- Calcul par blocs sauvegardés sur disque : le script peut être relancé et reprend où il s'était arrêté.

Usage :
    py scripts/compute_contextual_embeddings.py --model models/roberta-base-spacy   # modèle converti (voir README)
    py scripts/compute_contextual_embeddings.py --model roberta-base                # sur Colab, depuis le Hub
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", default="models/roberta-base-spacy")
p.add_argument("--out", default="data/emb_roberta")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--chunk", type=int, default=1024)
p.add_argument("--bf16", action="store_true", help="autocast bfloat16 sur CPU (AMX) : environ 3x plus rapide, cosinus >= 0.9999 avec fp32")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model, add_pooling_layer=False).to(device).eval()
texts = pd.read_pickle("data/dataset.pkl")["summary"].astype(str).tolist()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def embed(batch):
    enc = tok(batch, truncation=True, max_length=512, stride=128, return_overflowing_tokens=True,
              padding=True, return_tensors="pt")
    doc = enc.pop("overflow_to_sample_mapping").numpy()
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=args.bf16):
        h = model(**enc).last_hidden_state.float()
    m = enc["attention_mask"].unsqueeze(-1).float()
    mean = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
    cls = h[:, 0].cpu().numpy()
    M = np.vstack([mean[doc == d].mean(0) for d in range(len(batch))])
    C = np.vstack([cls[doc == d].mean(0) for d in range(len(batch))])
    return M, C, np.bincount(doc, minlength=len(batch))


n_win_total = 0
for c0 in range(0, len(texts), args.chunk):
    f = out / f"chunk_{c0:06d}.npz"
    if f.exists():
        continue
    t = time.time(); Ms, Cs, nw = [], [], []
    for b in range(c0, min(c0 + args.chunk, len(texts)), args.batch):
        M, C, w = embed(texts[b:min(b + args.batch, c0 + args.chunk, len(texts))])
        Ms.append(M); Cs.append(C); nw.append(w)
    np.savez(f, mean=np.vstack(Ms).astype(np.float32), cls=np.vstack(Cs).astype(np.float32), n_windows=np.concatenate(nw))
    print(f"{c0 + len(np.concatenate(nw))}/{len(texts)} documents  ({time.time() - t:.0f}s pour ce bloc)", flush=True)

files = sorted(out.glob("chunk_*.npz"))
if sum(len(np.load(f)["mean"]) for f in files) == len(texts):
    np.save(f"{args.out}_mean.npy", np.vstack([np.load(f)["mean"] for f in files]))
    np.save(f"{args.out}_cls.npy", np.vstack([np.load(f)["cls"] for f in files]))
    nw = np.concatenate([np.load(f)["n_windows"] for f in files])
    print("terminé ; documents découpés en plusieurs fenêtres :", int((nw > 1).sum()))
