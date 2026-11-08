| split                              | representation   |     C |   test accuracy |   test macro-F1 |
|:-----------------------------------|:-----------------|------:|----------------:|----------------:|
| temporal (train ≤2017, test ≥2020) | TF-IDF           | 10    |           0.543 |           0.384 |
| temporal (train ≤2017, test ≥2020) | RoBERTa (frozen) |  0.03 |           0.348 |           0.231 |
| random (same sizes)                | TF-IDF           | 10    |           0.51  |           0.373 |
| random (same sizes)                | RoBERTa (frozen) |  0.03 |           0.337 |           0.238 |