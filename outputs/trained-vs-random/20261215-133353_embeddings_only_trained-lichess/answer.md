Observations: After normalizing each token row to unit length, all seven adjacent pairs within rows 6–13 have positive cosines, ranging from +0.099 to +0.176. In contrast, all 64 cosines between rows 6–13 and rows 23–30 are negative, averaging −0.0445. The largest eigenvalue of the cosine matrix is 2.314; in 1,000 controls that independently randomized the sign of each weight, it ranged from 1.424 to 1.829.

Reasoning: The sign controls preserve every weight magnitude, so they match both row and column norms exactly. What distinguishes the actual embedding is the coordination of its *directions*: neighboring token IDs align in one group, while two entire groups point systematically away from each other. That pattern is consistent with a tied embedding learning distinctions among characters with different roles in PGN, rather than random weights merely matching trained weight sizes.

Answer: TRAINED

Probability trained: 99.9%