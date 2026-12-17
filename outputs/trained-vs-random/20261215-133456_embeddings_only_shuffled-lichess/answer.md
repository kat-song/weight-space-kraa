Observations: Across the 496 pairs of distinct token embeddings, the cosine similarities have mean 0.00025 and standard deviation 0.04382. Independently shuffling the 512 coordinates within each row gives a median standard deviation of 0.04412 over 2,000 trials. The largest absolute cosine, 0.164, is also within the shuffled 95% range of 0.119–0.178.

Reasoning: The shuffle preserves every token’s weight distribution and norm but destroys alignment between tokens. A trained, tied embedding would be expected to show some systematic alignment among characters with similar predictive roles in PGN. Instead, the rows look as unrelated as their shuffled counterparts, and their cosine spread is almost exactly the random-direction benchmark of \(1/\sqrt{512} \approx 0.04419\).

Answer: RANDOM  
Probability trained: 0.1%