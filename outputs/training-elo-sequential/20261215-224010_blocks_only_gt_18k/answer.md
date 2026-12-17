Observations: For each head, I measured how many singular values of the layer-normalization-scaled \(W_q^\top W_k\) product account for 90% of its squared Frobenius norm. In layer 0 the range was **1–7**; in layer 6 it was **38–49**. The later heads thus compare positions along many more directions than the early heads do.

Reasoning: This pattern is consistent with early heads tracking PGN notation and later heads distinguishing board situations. As a weak tie-breaker, I lean toward ABOVE 1800: if stronger players’ moves are more predictable from the board situation, learning those distinctions would be more useful. But the ranks do not identify what the directions encode, and predicting legal moves rewards board tracking at every rating. Without a reference model, this is only a slight lean.

Answer: ABOVE 1800

Probability above 1800: 52%