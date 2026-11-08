| name                      | representation            | model                  |   val macro-F1 |   test accuracy |   test macro-F1 | 95% CI         |   weighted-F1 |
|:--------------------------|:--------------------------|:-----------------------|---------------:|----------------:|----------------:|:---------------|--------------:|
| tfidf_linsvm              | TF-IDF                    | Linear SVM             |          0.416 |           0.544 |           0.437 | [0.411, 0.466] |         0.546 |
| tfidf_mlp                 | TF-IDF                    | MLP (PyTorch)          |          0.414 |           0.538 |           0.407 | [0.389, 0.432] |         0.537 |
| tfidf_logreg              | TF-IDF                    | Logistic regression    |          0.406 |           0.545 |           0.405 | [0.385, 0.431] |         0.541 |
| finetune_colab            | RoBERTa (fine-tuned, GPU) | Fine-tuned Transformer |          0.382 |           0.58  |           0.371 | [0.355, 0.393] |         0.567 |
| w2v_mlp                   | Word2Vec                  | MLP (PyTorch)          |          0.337 |           0.442 |           0.331 | [0.316, 0.347] |         0.454 |
| w2v_trained_logreg        | Word2Vec (trained)        | Logistic regression    |          0.329 |           0.408 |           0.316 | [0.302, 0.330] |         0.427 |
| roberta_hub_logreg        | RoBERTa-base Hub (frozen) | Logistic regression    |          0.309 |           0.388 |           0.294 | [0.279, 0.309] |         0.407 |
| w2v_glove_logreg          | Word2Vec (glove)          | Logistic regression    |          0.305 |           0.382 |           0.294 | [0.279, 0.307] |         0.403 |
| roberta_logreg            | RoBERTa (frozen)          | Logistic regression    |          0.24  |           0.332 |           0.231 | [0.219, 0.241] |         0.357 |
| finetune_cpu              | RoBERTa (fine-tuned, CPU) | Fine-tuned Transformer |          0.222 |           0.439 |           0.219 | [0.210, 0.232] |         0.412 |
| roberta_mlp               | RoBERTa (frozen)          | MLP (PyTorch)          |          0.232 |           0.324 |           0.214 | [0.202, 0.231] |         0.334 |
| baseline (majority class) | -                         | Majority class         |        nan     |           0.108 |           0.005 | [0.005, 0.005] |         0.021 |