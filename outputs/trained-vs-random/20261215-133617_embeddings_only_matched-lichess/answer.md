Observations: Token embedding norms range from 0.398 to 1.068, but the row directions show little alignment. Across the 496 token pairs, the RMS cosine similarity is 0.0490 and the largest absolute cosine is 0.150. In 2,000 trials that independently randomized the signs of the entries while preserving their magnitudes, the central 95% ranges for those statistics were 0.0446–0.0504 and 0.128–0.191, respectively.

Reasoning: The sign randomization preserves every row and column norm, so it tests whether the embedding directions show more structure than their scales alone would predict. Both the typical alignment and the strongest alignment look ordinary under that control. I would expect training on PGN to leave some directional relationships among characters with similar predictive roles, especially in a matrix shared by the input and output. The unequal norms alone are not evidence of training here.

Answer: RANDOM

Probability trained: 0.5%