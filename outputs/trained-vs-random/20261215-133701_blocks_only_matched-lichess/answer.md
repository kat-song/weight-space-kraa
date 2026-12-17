Observations: Across all 64 heads, the squared Frobenius norm of \(W_q^\top W_k\), divided by its expectation under random sign flips, averaged **1.00004**. The corresponding value for \(W_oW_v\) was **0.99995**. Within individual matrices, the largest singular value of \(\operatorname{sign}(W_q)\) was **0.9876–1.0002** times the independent-random-sign prediction across all eight layers.

Reasoning: The product test keeps the weight magnitudes fixed and asks whether the signed contributions reinforce or cancel differently than they would by chance. Neither attention product shows systematic alignment, and the query sign matrices show no spectral outlier. Training would typically leave some coordinated directions even if a random model matched the trained weight scales. Both tests instead look like random signs.

Answer: RANDOM

Probability trained: 0.1%