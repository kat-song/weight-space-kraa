Observations: All trained weights are far from initialization (W_q/W_k/W_v/W_o/W_fc/W_proj stds about 2–15× init; LayerNorm weights have moved from 1 toward ln1_w ≈ 0.24/0.46/0.71/0.75 and ln2_w ≈ 0.80/1.04/1.31/1.28 across layers), so the network has learned structure rather than staying random. Per-head, L0H2 is anomalous: Q/K singular values ≈ 8, Q–K canonical correlations ≈ 0.99, B=QᵀK norm ≈ 182 with positive trace, so it is a sharp same/previous-content matcher. L1 heads are also sharp (Q/K singular values ≈ 3.6–6.4, Q–K corr ≈ 0.92–0.95, B norms ≈ 24–42) and, crucially, their K/Q subspaces align very strongly with layer-0 value outputs (K vs previous O top ≈ 0.96–0.98, mean max ≈ 0.93–0.96; Q slightly weaker ≈ 0.83–0.85), the expected wiring of induction/copy heads reading a previous-token signal. L2 heads are sharper/diffuse (Q–K corr ≈ 0.73–0.80, high effective rank ≈ 45–52, traces near zero), consistent with broader/context integration. L3 heads have the largest value/output norms (OV norms ≈ 22–59; L3H1 ≈ 53, L3H5 ≈ 59) and some strong matched pairs (L3H1 Q–K corr ≈ 0.92, trace ≈ +89; L3H5 OV norm ≈ 59), consistent with late broad/copy or repetition boosting. MLP effective maps W_proj@W_fc are not unit-like (hidden input/output cosine abs mean ≈ 0.075–0.13, almost none >0.5) but have large low-rank structure (top singular values ≈ 51–130, map norms ≈ 157–191), so MLPs are doing learned transformations rather than identity. No forward pass was run; these are only linear-algebra statistics of the weights.

Heads:
L0H0 previous — moderate sharp matched Q/K (corr top ≈ 0.84/0.79/0.78, B norm ≈ 3.0, negative trace), relatively rank-1 value output (OV rank fraction ≈ 0.29), consistent with using the immediately previous character.
L0H1 previous — similar moderate matched Q/K (corr top ≈ 0.81/0.78/0.76, negative trace), OV rank fraction ≈ 0.27, consistent with previous-character/bigram use.
L0H2 copy/previous — strongest head: Q/K singular values ≈ 8, Q–K corr ≈ 0.99, B norm ≈ 182, positive trace; sharp content matching to an earlier same/previous context, most simply a previous-character/induction-style bigram head.
L0H3 local — matched Q/K (corr top ≈ 0.91/0.89/0.87, B norm ≈ 11, negative trace), moderate output, consistent with a few-char-back context.
L0H4 local/unclear — weaker matched Q/K (corr top ≈ 0.83/0.80/0.76, B norm ≈ 6.6, negative trace), lower output norm; best guess local rather than broad.
L0H5 previous — moderate matched Q/K (corr top ≈ 0.79/0.76/0.76), high rank-1 value output (rank fraction ≈ 0.27), consistent with previous-character use.
L1H0 copy — induction wiring: K aligns with layer-0 output (top ≈ 0.96, mean max ≈ 0.93), sharp Q/K (corr ≈ 0.92/0.91/0.89), negative trace (suppresses self).
L1H1 copy — same induction pattern (K vs prev O ≈ 0.97, mean max ≈ 0.95; Q/K corr ≈ 0.94/0.94/0.93; large negative trace).
L1H2 copy — strongest layer-1 K alignment (top ≈ 0.98, mean max ≈ 0.955), sharp Q/K (≈ 0.95/0.95/0.94), large negative trace.
L1H3 copy — K vs prev O ≈ 0.98/0.98/0.97, mean max ≈ 0.951; Q/K corr ≈ 0.94/0.93/0.93; negative trace.
L1H4 copy — K vs prev O ≈ 0.97, mean max ≈ 0.945; Q/K corr ≈ 0.94/0.94/0.93; negative trace.
L1H5 copy — K vs prev O ≈ 0.97/0.96/0.96, mean max ≈ 0.942; Q/K corr ≈ 0.93/0.93/0.92; negative trace.
L2H0 broad — Q/K corr lower (≈ 0.80/0.77/0.76), trace near zero (+2), high effective rank ≈ 46; integrates farther context rather than tightly copying.
L2H1 broad — Q/K corr ≈ 0.78/0.76/0.75, positive trace (+9), high rank ≈ 52; broader context integration.
L2H2 broad/unclear — Q/K corr ≈ 0.77/0.75/0.73, negative trace (−16), high rank ≈ 49; no sharp induction signature, best guess broad.
L2H3 broad — Q/K corr ≈ 0.77/0.76/0.75, near-zero trace, high rank ≈ 52; broad/context.
L2H4 broad — Q/K corr ≈ 0.80/0.77/0.76, small negative trace, high rank ≈ 50; broad/context.
L2H5 broad — Q/K corr ≈ 0.79/0.78/0.77, near-zero trace, high rank ≈ 49; broad/context.
L3H0 broad/copy — large output norm (OV ≈ 30, top SV ≈ 8.4), positive trace (+48), Q/K corr ≈ 0.80/0.75/0.74; late repetition/context boosting.
L3H1 copy — very sharp matched pair (Q/K corr ≈ 0.92/0.92/0.91), large positive trace (+89), large output norm (OV ≈ 53); strong induction/repetition head.
L3H2 broad/copy — large output norm (OV ≈ 35, top SV ≈ 11.9), near-zero trace, Q/K corr ≈ 0.85/0.75/0.73; late context/repetition.
L3H3 broad/copy — large output norm (OV ≈ 36, top SV ≈ 12.4), near-zero trace, Q/K corr ≈ 0.85/0.75/0.74; late context/repetition.
L3H4 broad/copy — large output norm (OV ≈ 32, top SV ≈ 9.5), positive trace (+13), Q/K corr ≈ 0.76/0.74/0.72; late context/repetition.
L3H5 copy/broad — largest output norm (OV ≈ 59, top SV ≈ 22), Q/K corr ≈ 0.82/0.79/0.75, near-zero trace; strong late repetition/context head.

Reasoning: The decisive observation is the layer-0 → layer-1 wiring: sharp matched Q/K heads in L0 (especially L0H2) plus L1 keys/queries aligning strongly with L0 value outputs, with negative self-trace, is the classic previous-token → induction/copy motif. That motif is only useful when earlier order predicts later order, i.e. when lines are used as is; randomly shuffling characters inside lines would destroy previous-character and induction predictability, leaving at most weak unigram/broad counting heads. The weights instead show many sharp previous/copy heads and large trained later-layer outputs, so I judge order = as is. Among as-is corpora, the evidence is weaker: all three are normalized to the same 28 characters, and I do not have tok_emb/W_out, so I cannot read letter unigram or next-logit biases directly. The strong exact-match/induction wiring fits repeated code identifiers/keywords and line-start indentation best, but English repeated phrases and romaji particles/suffixes would also support induction. I therefore treat corpus as uncertain and give python only a modest edge because code has the most repeated exact tokens/identifiers and meaningful indentation after newline.

corpus: python
order: as is
probabilities: python=0.42 romaji=0.30 english=0.28; as is=0.82 shuffled=0.18