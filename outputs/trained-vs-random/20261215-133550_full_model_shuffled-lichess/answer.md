Observations: Independently randomizing the sign of each weight, while preserving its magnitude, barely changed the measured spectra. For `W_fc.0`, the largest singular value was 0.500 before randomization and 0.501 after; the effective rank was 402.95 versus 403.40. For `pos_emb`, the largest singular value was 0.594 versus 0.595. The positional vectors also showed no appreciable local alignment: mean cosine similarity was −0.0012 at lag 1 and −0.0022 at lag 2.

Reasoning: The sign comparison controls for trained-looking weight scales, preserving even individual row and column norms. After extensive training, I would expect some matrices to have coordinated weight directions that this randomization disrupts. Instead, both the embeddings and the transformer matrices tested look like their randomized controls. The lack of local structure in the positional embeddings reinforces that judgment.

Answer: RANDOM  
Probability trained: 0.01%