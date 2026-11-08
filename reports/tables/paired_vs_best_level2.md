| name                      |   Δ macro-F1 (best − model) | 95% CI         | significant   |
|:--------------------------|----------------------------:|:---------------|:--------------|
| baseline (majority class) |                       0.432 | [0.406, 0.461] | yes           |
| tfidf_logreg              |                       0.03  | [0.010, 0.053] | yes           |
| w2v_trained_logreg        |                       0.122 | [0.097, 0.149] | yes           |
| w2v_glove_logreg          |                       0.145 | [0.119, 0.171] | yes           |
| w2v_mlp                   |                       0.107 | [0.083, 0.132] | yes           |
| tfidf_mlp                 |                       0.029 | [0.009, 0.050] | yes           |
| roberta_logreg            |                       0.208 | [0.181, 0.234] | yes           |
| roberta_mlp               |                       0.222 | [0.196, 0.250] | yes           |
| finetune_cpu              |                       0.217 | [0.190, 0.243] | yes           |
| roberta_hub_logreg        |                       0.144 | [0.118, 0.171] | yes           |
| finetune_colab            |                       0.064 | [0.039, 0.089] | yes           |