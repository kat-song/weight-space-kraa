Observations: The 40 block weight arrays are present and the input/output embeddings (tok_emb, pos_emb, lnf_w, lnf_b, W_out, b_out) are withheld, as confirmed by the missing final-layer keys. Everything in the blocks is far from initialization: per-head Wq/Wk norms are about 3-7 in L0 except L0H2 (||Wq||=30.818, ||Wk||=28.300), about 10-18 in L1-L3; Wv/Wo norms are about 5-18 versus init expectations of roughly 3.1 per head for Wv and 1.1 per head for Wo. LayerNorm weights have moved from 1: ln1_w mean 0.240/0.458/0.705/0.755 across layers 0-3, ln2_w mean 0.801/1.043/1.312/1.278, with nonzero biases. Attention geometry shows no clean diagonal/identity or shift signature: QK row-space alignment is only ~0.43-0.69 except L0H2 at 0.942; QK diagonal dominance is ~0.003-0.012; QK is far from alpha*I (error ~1); the symmetric part has large positive and negative eigenvalues and the leading singular value is a small fraction of the sum (top/sum ~0.02-0.32). Thus attention offsets (previous/local/broad/copy) cannot be read exactly without tok_emb/pos_emb. The clearest exception is L0H2: very large, mutually aligned Q/K with ||WqᵀWk||=182.4, trace 32.8, symmetric positive/negative 328/-295, skew 131, a strong scaled content-match/induction signature. L3H1 is the next strongest possible copy/write head: QK trace +89.216, symmetric positive 138.2 vs negative -49.0, row alignment 0.657, and the largest value/output norms (||Wv||=17.885, ||Wo||=18.331). MLPs are high-rank (rank-90 ~251-317 of 384, leading singular value only ~0.006-0.036 of the sum), fc/proj row-column alignment is slightly negative (-0.01 to -0.118), and P@Fc has large mixed-sign symmetric structure with no diagonal dominance, indicating trained feature mixing rather than a simple copy path.

Heads:
L0H0 unclear: small diffuse QK (||Wq||=3.305, ||Wk||=4.180, ||QK||=3.048, top/sum=0.191); no offset signature.
L0H1 unclear: small diffuse QK (||QK||=1.838, top/sum=0.104).
L0H2 copy: anomalous large aligned Q/K (30.818/28.300, row alignment 0.942, ||QK||=182.435); strong scaled content-match/induction signature.
L0H3 unclear: moderate QK (||QK||=11.352, trace -7.987, mixed positive/negative eigenvalues).
L0H4 unclear: one dominant negative QK direction (abs eigenvalue 4.396, top/sum=0.320) but no clear previous/local rule.
L0H5 unclear: small diffuse QK (||QK||=2.579, top/sum=0.192).
L1H0 unclear: high-gain but diffuse QK (||QK||=23.665, trace -26.105, top/sum=0.128).
L1H1 unclear: high-gain diffuse QK (||QK||=35.513, trace -44.993, top/sum=0.133).
L1H2 unclear: largest L1 QK norm (||QK||=41.781, trace -60.565) but still mixed-sign/high-rank.
L1H3 unclear: high-gain diffuse QK (||QK||=36.837, trace -44.484).
L1H4 unclear: high-gain diffuse QK (||QK||=37.382, trace -46.580).
L1H5 unclear: high-gain diffuse QK (||QK||=36.211, trace -39.709).
L2H0 broad: diffuse high-rank QK (||QK||=38.575, trace +1.954, top/sum=0.045, balanced positive/negative symmetric part).
L2H1 broad: diffuse high-rank QK (||QK||=33.108, trace +9.456, top/sum=0.039).
L2H2 broad: diffuse high-rank QK (||QK||=25.229, trace -16.209, top/sum=0.050).
L2H3 broad: diffuse high-rank QK (||QK||=32.822, trace -11.833, top/sum=0.036).
L2H4 broad: diffuse high-rank QK (||QK||=36.828, trace -7.386, top/sum=0.037).
L2H5 broad: diffuse high-rank QK (||QK||=35.354, trace -10.282, top/sum=0.039).
L3H0 unclear: moderately positive QK (trace +47.894, sympos 137.8 vs symneg -89.9) but no clear offset.
L3H1 copy: strongest positive content-match/write head (trace +89.216, sympos 138.2 vs symneg -49.0, row alignment 0.657, ||Wv||=17.885, ||Wo||=18.331).
L3H2 unclear: diffuse QK (||QK||=21.042, trace +3.193, top/sum=0.043).
L3H3 unclear: diffuse QK (||QK||=22.349, trace +1.527, top/sum=0.041).
L3H4 unclear: diffuse QK (||QK||=25.995, trace +12.887, top/sum=0.038).
L3H5 unclear: large value/output norms (||Wv||=17.993, ||Wo||=18.512) but diffuse QK (trace +1.391, top/sum=0.046).

Reasoning: The weights show a trained model with at least one strong content-matching/induction head (L0H2, possibly L3H1) and deep high-gain MLP/attention parameters. That pattern is much more consistent with as-is sequential text, where bigram/trigram structure, repeated identifiers/words, indentation, and induction cues exist, than with within-line shuffled text, which would destroy local order and make previous/local/copy attention mostly useless. The evidence is not decisive because tok_emb, pos_emb, and the output layer are unavailable, so exact attention targets cannot be computed. Among as-is corpora, Python source best fits the observed emphasis on rigid local/line structure: indentation is preserved, symbols are collapsed to spaces, keywords/identifiers/boilerplate repeat, and docstrings are removed, leaving a small-character model with exploitable repeated tokens and line-start structure. English is plausible but more diffuse; romaji would rely more on regular phonotactic alternation than on the observed cross-context copy machinery.

corpus: python
order: as is
probabilities: python=0.52 romaji=0.15 english=0.33; as is=0.72 shuffled=0.28