| name                      | representation   | model               |   val macro-F1 |   test accuracy |   test macro-F1 | 95% CI         |   weighted-F1 |
|:--------------------------|:-----------------|:--------------------|---------------:|----------------:|----------------:|:---------------|--------------:|
| tfidf_linsvm_L1           | TF-IDF           | Linear SVM          |          0.647 |           0.688 |           0.65  | [0.631, 0.669] |         0.688 |
| w2v_mlp_L1                | Word2Vec         | MLP (PyTorch)       |          0.591 |           0.625 |           0.594 | [0.575, 0.612] |         0.629 |
| roberta_logreg_L1         | RoBERTa (frozen) | Logistic regression |          0.518 |           0.567 |           0.521 | [0.503, 0.536] |         0.576 |
| baseline (majority class) | -                | Majority class      |        nan     |           0.392 |           0.094 | [0.091, 0.096] |         0.22  |