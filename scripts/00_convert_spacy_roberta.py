"""Convert the RoBERTa-base contained in spaCy en_core_web_trf 3.8.0 into a Hugging Face model.

Why: the Hugging Face Hub was not reachable from the machine used to run the project; the only pretrained
Transformer available was the one of the spaCy package (GitHub releases of explosion/spacy-models).
Warning: spaCy fine-tuned these weights for tagging, parsing and NER (OntoNotes); this is therefore
not exactly the original `roberta-base` checkpoint.

Preparation (PowerShell):
    Invoke-WebRequest https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl -OutFile trf.whl
    Expand-Archive trf.whl models/trf          # (a .whl is a .zip; rename it to .zip if needed)
Output: models/roberta-base-spacy/ (config, safetensors weights, tokenizer), usable with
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

# 1. Tokenizer: vocabulary and BPE merges of the spaCy model -> RobertaTokenizerFast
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

# 2. Weights: curated-transformers -> Hugging Face names (q, k, v concatenated in mha.input)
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

# 3. Check: same hidden states as the spaCy model on a sample text
text = "This project develops photovoltaic cells with perovskite materials for low-cost solar energy."
ids = tok(text, return_tensors="pt")["input_ids"]
assert ids[0, 1:-1].tolist() == bpe.encode_as_ids(text), "different tokenization"
with torch.no_grad():
    diff = (hf(ids).last_hidden_state - cur(ids, AttentionMask(torch.ones_like(ids, dtype=torch.bool))).all_outputs[-1]).abs().max()
print(f"maximum difference with the spaCy model: {diff:.2e}")   # observed: 8e-06
