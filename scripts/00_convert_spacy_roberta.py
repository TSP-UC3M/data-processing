"""Convertit le RoBERTa-base contenu dans spaCy en_core_web_trf 3.8.0 en modèle Hugging Face.

Pourquoi : le Hub Hugging Face n'était pas accessible depuis la machine d'exécution ; le seul Transformer
pré-entraîné disponible était celui du paquet spaCy (releases GitHub de explosion/spacy-models).
Attention : spaCy a ajusté ces poids pour le tagging, le parsing et la NER (OntoNotes) ; ce n'est donc
pas exactement le checkpoint original `roberta-base`.

Préparation (PowerShell) :
    Invoke-WebRequest https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl -OutFile trf.whl
    Expand-Archive trf.whl models/trf          # (un .whl est un .zip ; renommer en .zip si besoin)
Sortie : models/roberta-base-spacy/ (config, poids safetensors, tokenizer), utilisable par
AutoModel.from_pretrained / AutoTokenizer.from_pretrained.
"""
import json
from pathlib import Path

import spacy
import torch
from curated_transformers.models.attention import AttentionMask
from tokenizers import ByteLevelBPETokenizer
from tokenizers.processors import RobertaProcessing
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

SRC = "models/trf/en_core_web_trf/en_core_web_trf-3.8.0"
OUT = Path("models/roberta-base-spacy"); OUT.mkdir(parents=True, exist_ok=True)

nlp = spacy.load(SRC, exclude=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler"])
model = nlp.get_pipe("transformer").model
bpe = [n for n in model.walk() if n.name == "byte_bpe_encoder"][0].attrs["byte_bpe_processor"]
cur = [n for n in model.walk() if n.shims][0].shims[0]._model.eval()
sd = cur.state_dict()

# 1. Tokenizer : vocabulaire et fusions BPE du modèle spaCy -> RobertaTokenizerFast
json.dump(bpe.vocab, open(OUT / "vocab.json", "w"))
with open(OUT / "merges.txt", "w") as f:
    f.write("#version: 0.2\n")
    for a, b in bpe.merges:
        f.write(f"{a} {b}\n")
bt = ByteLevelBPETokenizer(str(OUT / "vocab.json"), str(OUT / "merges.txt"))
bt._tokenizer.post_processor = RobertaProcessing(("</s>", 2), ("<s>", 0))
tok = RobertaTokenizerFast(tokenizer_object=bt._tokenizer, bos_token="<s>", eos_token="</s>", sep_token="</s>",
                           cls_token="<s>", unk_token="<unk>", pad_token="<pad>", mask_token="<mask>", model_max_length=512)
tok.save_pretrained(OUT)

# 2. Poids : curated-transformers -> nommage Hugging Face (q, k, v concaténés dans mha.input)
cfg = RobertaConfig(vocab_size=50265, hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
                    max_position_embeddings=514, type_vocab_size=1, layer_norm_eps=1e-5, pad_token_id=1, bos_token_id=0, eos_token_id=2)
hf = RobertaModel(cfg, add_pooling_layer=False)
p = "curated_encoder."
new = {"embeddings.word_embeddings.weight": sd[p + "embeddings.inner.word_embeddings.weight"],
       "embeddings.token_type_embeddings.weight": sd[p + "embeddings.inner.token_type_embeddings.weight"],
       "embeddings.position_embeddings.weight": sd[p + "embeddings.inner.position_embeddings.weight"],
       "embeddings.LayerNorm.weight": sd[p + "embeddings.inner.layer_norm.weight"],
       "embeddings.LayerNorm.bias": sd[p + "embeddings.inner.layer_norm.bias"]}
for i in range(12):
    q, h = f"{p}layers.{i}.", f"encoder.layer.{i}."
    W, B = sd[q + "mha.input.weight"], sd[q + "mha.input.bias"]
    for j, n in enumerate(("query", "key", "value")):
        new[h + f"attention.self.{n}.weight"] = W[768 * j:768 * (j + 1)]
        new[h + f"attention.self.{n}.bias"] = B[768 * j:768 * (j + 1)]
    for a, b in (("attention.output.dense", "mha.output"), ("attention.output.LayerNorm", "attn_output_layernorm"),
                 ("intermediate.dense", "ffn.intermediate"), ("output.dense", "ffn.output"),
                 ("output.LayerNorm", "ffn_output_layernorm")):
        new[h + a + ".weight"] = sd[q + b + ".weight"]; new[h + a + ".bias"] = sd[q + b + ".bias"]
print(hf.load_state_dict(new, strict=True))
hf.eval().save_pretrained(OUT)

# 3. Vérification : mêmes états cachés que le modèle spaCy sur un texte
text = "This project develops photovoltaic cells with perovskite materials for low-cost solar energy."
ids = tok(text, return_tensors="pt")["input_ids"]
assert ids[0, 1:-1].tolist() == bpe.encode_as_ids(text), "tokenisation différente"
with torch.no_grad():
    diff = (hf(ids).last_hidden_state - cur(ids, AttentionMask(torch.ones_like(ids, dtype=torch.bool))).all_outputs[-1]).abs().max()
print(f"écart maximal avec le modèle spaCy : {diff:.2e}")   # observé : 8e-06
