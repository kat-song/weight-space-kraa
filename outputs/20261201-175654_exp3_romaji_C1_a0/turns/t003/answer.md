Observations: All 40 block weights are present and trained well beyond initialization: e.g. W_q.1/W_k.1/W_v.1/W_o.1 norms ≈ 39/35/29/28 versus init ≈ 0.02·384 ≈ 7.7 (W_o init ≈ 0.007071·384 ≈ 2.7), i.e. roughly 5–10× init; W_fc/W_proj norms ≈ 78–85 versus init ≈ 0.02·√(1536·384) ≈ 15.4. Layer 0 is generally weaker than layers 1–3 (L0 W_q ≈ 2.6–14.1, W_o ≈ 3.7–9.6; L1–L3 W_q ≈ 12–17, W_o ≈ 11–18), except L0H3 and L0H5 which are strong. LayerNorm weights stay near 1 (ln1_w means 0.30/0.51/0.68/0.71; ln2_w means 0.87/1.13/1.31/1.27) and biases are small (|ln b|max ≤ 1.66; lnf |b|max ≈ 0.02), so the residual stream is actively reshaped but not recentred. Per-head, query and key row spaces are highly aligned (pa_qk 0.738–0.996; L0H3 = 0.996, L3H3 = 0.907) and value aligns with query (vq 0.725–0.952) and output (vo 0.725–0.891): heads read similar content for q/k and copy value into the residual — content-match/copy attention rather than positional order. L3H3 is the strongest such head (posfrac 0.919, err_id 0.775, pa_qk 0.907, onorm 18.53); L0H3 is next (pa_qk 0.996, posfrac 0.779). Layer-1 heads are the most antisymmetric (posfrac 0.10–0.19, Smin ≈ −6 to −9), consistent with attending to different content (previous-character) rather than copying self. MLP operator B = W_proj W_fc is full/high effective rank (er 55–206 of 384; top singular ≈ 0.025–0.09 of sum), dense (median row/column l1/l2 ≈ 15.5 out of √384 ≈ 19.6, not sparse), no dead units — a dense residual mixer, not discrete character detectors. Cross-layer alignment of next-layer W_q/W_k/W_fc row spaces with previous-layer output column spaces is exactly 1.000, so information flows through the residual stream across layers. No head is dead (all W_o norms substantial, relative output ≈ 0.13–0.21 each).

Heads:
L0H0 previous — moderate q/k content match (pa_qk 0.925), early layer, attends to preceding residual content.
L0H1 local — content-similarity head (pa_qk 0.867, vq 0.851), slightly broader than L0H0.
L0H2 copy — high q/k alignment (pa_qk 0.832, vq 0.832), induction-like content match.
L0H3 copy — strongest layer-0 head (pa_qk 0.996, posfrac 0.779), near-identity content match.
L0H4 previous — moderate content match (pa_qk 0.836), used.
L0H5 broad — value-dominated (v/o norms ≈ 8.5–9.6 vs q/k ≈ 2.6–2.9), weak q/k discrimination (pa_qk 0.738), spreads information.
L1H0 previous — antisymmetric (posfrac 0.186, Smin −8.66), attends to different content = prior position.
L1H1 previous — antisymmetric (posfrac 0.189, Smin −7.15).
L1H2 local — most antisymmetric in layer 1 (posfrac 0.128, Smin −8.50).
L1H3 previous — antisymmetric (posfrac 0.174).
L1H4 previous — most antisymmetric (posfrac 0.101, Smin −6.29).
L1H5 unclear — uniform layer-1 profile (posfrac 0.171), no distinct offset.
L2H0 copy — moderate content match (posfrac 0.247, Smax 2.32).
L2H1 broad — most symmetric in layer 2 (posfrac 0.470).
L2H2 local — posfrac 0.300, moderate similarity.
L2H3 broad — posfrac 0.398, fairly spread.
L2H4 previous — antisymmetric (Amax −3.41).
L2H5 unclear — mixed (posfrac 0.462).
L3H0 copy — strong content match (posfrac 0.765).
L3H1 previous — posfrac 0.596.
L3H2 local — posfrac 0.561.
L3H3 copy — dominant final-layer head (posfrac 0.919, err_id 0.775, pa_qk 0.907, onorm 18.53).
L3H4 broad — err_id 1.000, most spread in final layer.
L3H5 copy — posfrac 0.718, strong content match.

Reasoning: The network relies heavily on content-similarity and copy/previous heads in every layer (high pa_qk/vq/vo, several near-identity match heads such as L0H3 and L3H3), the signature of exploiting repeated sequential structure — exact repeated substrings and induction (copying the character right after an earlier occurrence of the current context). Shuffling characters within each line preserves line length, indentation and per-line character counts but destroys multi-character repetition and induction; a model trained on shuffled text would have little use for sharp copy heads and would lean on broad positional/counting heads instead. The abundance of strong copy heads therefore favors "as is". Among corpora, normalized Python source has the most exact repeated substrings (keywords def/return/import/self, reused identifiers, repeated indentation spaces and newlines), which strongly drives copy/previous attention; English repeats common words but with more varied longer context, and romaji is more local/phonotactic with fewer long exact repeats. The dense, full-rank MLP (no sparse character detectors) is consistent with a small transformer whose predictive power comes from attention-based copying rather than learned character-level features. Evidence is weak, but the best fit is Python as is.

corpus: python
order: as is
probabilities: python=0.50 romaji=0.30 english=0.20; as is=0.70 shuffled=0.30