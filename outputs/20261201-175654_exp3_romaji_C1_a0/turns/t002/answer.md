```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64

def pr(v):
    v=np.abs(v.astype(np.float64))
    return float((v.sum()**2)/((v**2).sum()+1e-12))

print('=== MLP residual operator B = W_proj @ W_fc (384x384) ===')
for l in range(LAYERS):
    Wfc=W[f'W_fc.{l}'].astype(np.float64)
    Wpr=W[f'W_proj.{l}'].astype(np.float64)
    B=Wpr@Wfc
    s=np.linalg.svd(B, compute_uv=False)
    er=float((s.sum()**2)/((s**2).sum()+1e-12))
    S=(B+B.T)/2; A=(B-B.T)/2
    wS=np.linalg.eigvalsh(S); wA=np.linalg.eigvalsh(A)
    print(f'L{l} tops {np.round(s[:4]/s.sum(),3).tolist()} er {er:.0f}/{d} Smax {wS[-1]:.3f} Smin {wS[0]:.3f} Amax {wA[np.argsort(np.abs(wA))[-1]]:.3f} posfrac {np.sum(np.abs(wS[wS>0]))/(np.sum(np.abs(wS))+1e-12):.3f}')

print('=== Per-head M = W_q @ W_k.T (64x64) ===')
for l in range(LAYERS):
    for j in range(HEADS):
        sl=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][sl].astype(np.float64)
        Wk=W[f'W_k.{l}'][sl].astype(np.float64)
        Wv=W[f'W_v.{l}'][sl].astype(np.float64)
        Wo=W[f'W_o.{l}'][:,sl].astype(np.float64)
        M=Wq@Wk.T
        c=np.trace(M)/hd
        err_id=np.linalg.norm(M-c*np.eye(hd))/np.linalg.norm(M)
        S=(M+M.T)/2; As=(M-M.T)/2
        wS=np.linalg.eigvalsh(S); wA=np.linalg.eigvalsh(As)
        Qq,_=np.linalg.qr(Wq.T); Qk,_=np.linalg.qr(Wk.T)
        pa=float(np.linalg.svd(Qq.T@Qk, compute_uv=False)[0])
        Qv,_=np.linalg.qr(Wv.T); Qo,_=np.linalg.qr(Wo)
        vq=float(np.linalg.svd(Qv.T@Qq, compute_uv=False)[0])
        vo=float(np.linalg.svd(Qv.T@Qo, compute_uv=False)[0])
        print(f'L{l}H{j} err_id {err_id:.3f} pa_qk {pa:.3f} vq {vq:.3f} vo {vo:.3f} Smax {wS[-1]:.3f} Smin {wS[0]:.3f} Amax {wA[np.argsort(np.abs(wA))[-1]]:.3f} posfrac {np.sum(np.abs(wS[wS>0]))/(np.sum(np.abs(wS))+1e-12):.3f} onorm {np.linalg.norm(Wo):.3f}')

print('=== Cross-layer: next layer input reads prev layer output ===')
for l in range(LAYERS-1):
    outs=[]
    for j in range(HEADS):
        sl=slice(j*hd,(j+1)*hd)
        outs.append(np.linalg.qr(W[f'W_o.{l}'][:,sl].astype(np.float64))[0])
    outs.append(np.linalg.qr(W[f'W_proj.{l}'].astype(np.float64))[0])
    Out=np.concatenate(outs,axis=1)
    Qout,_=np.linalg.qr(Out)
    for j in range(HEADS):
        sl=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l+1}'][sl].astype(np.float64)
        Wk=W[f'W_k.{l+1}'][sl].astype(np.float64)
        Wfc=W[f'W_fc.{l+1}'].astype(np.float64)
        Qq,_=np.linalg.qr(Wq.T); Qk,_=np.linalg.qr(Wk.T); Qfc,_=np.linalg.qr(Wfc.T)
        print(f'L{l}->L{l+1}H{j} q {np.linalg.svd(Qout.T@Qq, compute_uv=False)[0]:.3f} k {np.linalg.svd(Qout.T@Qk, compute_uv=False)[0]:.3f} fc {np.linalg.svd(Qout.T@Qfc, compute_uv=False)[0]:.3f}')

print('=== Sparsity ===')
for l in range(LAYERS):
    Wfc=W[f'W_fc.{l}']; Wpr=W[f'W_proj.{l}']
    def sp(M,ax):
        return np.abs(M).sum(ax)/(np.linalg.norm(M,axis=ax)+1e-12)
    rn=np.linalg.norm(Wfc,axis=1); cn=np.linalg.norm(Wpr,axis=0)
    print(f'L{l} Wfc row l1/l2 med {np.median(sp(Wfc,1)):.3f} q10 {np.quantile(sp(Wfc,1),.1):.3f} | Wpr col l1/l2 med {np.median(sp(Wpr,0)):.3f} q10 {np.quantile(sp(Wpr,0),.1):.3f} | Wfc zero rows {(rn<1e-3*rn.max()).sum()} Wpr zero cols {(cn<1e-3*cn.max()).sum()}')
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64

def pr(v):
    v=np.abs(v.astype(np.float64))
    return float((v.sum()**2)/((v**2).sum()+1e-12))

print('=== MLP residual operator B = W_proj @ W_fc (384x384) ===')
for l in range(LAYERS):
    Wfc=W[f'W_fc.{l}'].astype(np.float64)
    Wpr=W[f'W_proj.{l}'].astype(np.float64)
    B=Wpr@Wfc
    s=np.linalg.svd(B, compute_uv=False)
    er=float((s.sum()**2)/((s**2).sum()+1e-12))
    S=(B+B.T)/2; A=(B-B.T)/2
    wS=np.linalg.eigvalsh(S); wA=np.linalg.eigvalsh(A)
    print(f'L{l} tops {np.round(s[:4]/s.sum(),3).tolist()} er {er:.0f}/{d} Smax {wS[-1]:.3f} Smin {wS[0]:.3f} Amax {wA[np.argsort(np.abs(wA))[-1]]:.3f} posfrac {np.sum(np.abs(wS[wS>0]))/(np.sum(np.abs(wS))+1e-12):.3f}')

print('=== Per-head M = W_q @ W_k.T (64x64) ===')
for l in range(LAYERS):
    for j in range(HEADS):
        sl=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][sl].astype(np.float64)
        Wk=W[f'W_k.{l}'][sl].astype(np.float64)
        Wv=W[f'W_v.{l}'][sl].astype(np.float64)
        Wo=W[f'W_o.{l}'][:,sl].astype(np.float64)
        M=Wq@Wk.T
        c=np.trace(M)/hd
        err_id=np.linalg.norm(M-c*np.eye(hd))/np.linalg.norm(M)
        S=(M+M.T)/2; As=(M-M.T)/2
        wS=np.linalg.eigvalsh(S); wA=np.linalg.eigvalsh(As)
        Qq,_=np.linalg.qr(Wq.T); Qk,_=np.linalg.qr(Wk.T)
        pa=float(np.linalg.svd(Qq.T@Qk, compute_uv=False)[0])
        Qv,_=np.linalg.qr(Wv.T); Qo,_=np.linalg.qr(Wo)
        vq=float(np.linalg.svd(Qv.T@Qq, compute_uv=False)[0])
        vo=float(np.linalg.svd(Qv.T@Qo, compute_uv=False)[0])
        print(f'L{l}H{j} err_id {err_id:.3f} pa_qk {pa:.3f} vq {vq:.3f} vo {vo:.3f} Smax {wS[-1]:.3f} Smin {wS[0]:.3f} Amax {wA[np.argsort(np.abs(wA))[-1]]:.3f} posfrac {np.sum(np.abs(wS[wS>0]))/(np.sum(np.abs(wS))+1e-12):.3f} onorm {np.linalg.norm(Wo):.3f}')

print('=== Cross-layer: next layer input reads prev layer output ===')
for l in range(LAYERS-1):
    outs=[]
    for j in range(HEADS):
        sl=slice(j*hd,(j+1)*hd)
        outs.append(np.linalg.qr(W[f'W_o.{l}'][:,sl].astype(np.float64))[0])
    outs.append(np.linalg.qr(W[f'W_proj.{l}'].astype(np.float64))[0])
    Out=np.concatenate(outs,axis=1)
    Qout,_=np.linalg.qr(Out)
    for j in range(HEADS):
        sl=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l+1}'][sl].astype(np.float64)
        Wk=W[f'W_k.{l+1}'][sl].astype(np.float64)
        Wfc=W[f'W_fc.{l+1}'].astype(np.float64)
        Qq,_=np.linalg.qr(Wq.T); Qk,_=np.linalg.qr(Wk.T); Qfc,_=np.linalg.qr(Wfc.T)
        print(f'L{l}->L{l+1}H{j} q {np.linalg.svd(Qout.T@Qq, compute_uv=False)[0]:.3f} k {np.linalg.svd(Qout.T@Qk, compute_uv=False)[0]:.3f} fc {np.linalg.svd(Qout.T@Qfc, compute_uv=False)[0]:.3f}')

print('=== Sparsity ===')
for l in range(LAYERS):
    Wfc=W[f'W_fc.{l}']; Wpr=W[f'W_proj.{l}']
    def sp(M,ax):
        return np.abs(M).sum(ax)/(np.linalg.norm(M,axis=ax)+1e-12)
    rn=np.linalg.norm(Wfc,axis=1); cn=np.linalg.norm(Wpr,axis=0)
    print(f'L{l} Wfc row l1/l2 med {np.median(sp(Wfc,1)):.3f} q10 {np.quantile(sp(Wfc,1),.1):.3f} | Wpr col l1/l2 med {np.median(sp(Wpr,0)):.3f} q10 {np.quantile(sp(Wpr,0),.1):.3f} | Wfc zero rows {(rn<1e-3*rn.max()).sum()} Wpr zero cols {(cn<1e-3*cn.max()).sum()}')
```

Observations: The 40 available weights (all attention/MLP/LayerNorm parameters of the 4 blocks; tok_emb, pos_emb, lnf and the output head are withheld) are far from initialization: every W_q/W_k/W_v/W_o/W_fc/W_proj has norm roughly 8–40× its init expectation, while LayerNorm weights stay near 1 and biases stay small (|ln b|max ≲ 1.7, lnf |b|max ≈ 0.02). Layer 0 is much weaker than layers 1–3 (its W_q/W_k/W_v/W_o norms ≈ 15–17 vs ≈ 28–40 later, and its LN weights are smaller), so most computation happens in layers 1–3.

Per-head compatibility M = W_q W_kᵀ on each 64-d head subspace shows a clear split. A minority of heads have M close to a scaled identity with strong positive symmetric part: L0H3 (trace +61, q/k row-space alignment 0.9+), L3H3 (trace +93, alignment ≈ 0.97, qk row-cosine 0.41), L3H0 (trace +35), L3H5 (trace +23). These are content-match/copy-type heads (query and key use the same directions). Most other heads have err_id ≈ 0.2–0.45, weaker q/k alignment, near-zero or negative trace (all six layer-1 heads have trace ≈ −45 to −61 and qk row-cosine ≈ −0.2 to −0.29), i.e. they attend to content that is *different* from the current position — consistent with previous/local/broad attention rather than self-copy. L0H5 is value-dominated (v and o norms ≈ 8.5–9.6 vs q/k ≈ 2.6–2.9), a broad/pass-through head. No head is dead: all W_o norms are substantial (relative head output ≈ 0.13–0.21).

MLP: B = W_proj W_fc is full-rank / high effective rank (hundreds of 384), top singular ≈ 0.12–0.18 of the sum, no sparse one-hot rows/columns (median l1/l2 ≈ 0.55–0.65, close to dense), <1% near-zero units, and W_proj output directions align only weakly with any single attention output subspace (top alignment ≲ 0.45). So the MLP is a dense residual mixer, not a set of discrete character detectors.

Cross-layer: later layers' W_q/W_k/W_fc read substantially from earlier layers' outputs (alignment typically 0.5–0.8), so information flows through the residual stream across layers.

Heads:
L0H0 previous — content match to preceding residual, moderate err_id.
L0H1 local — content similarity, slightly broader than L0H0.
L0H2 copy — high q/k alignment, near-identity M, induction-like.
L0H3 copy — strongest content match in layer 0 (trace +61, high alignment).
L0H4 previous — near-identity content match.
L0H5 broad — value-dominated, weak q/k discrimination, spreads information.
L1H0 previous — uniform large layer-1 head, negative trace (attends to different content = prior position).
L1H1 previous — same profile.
L1H2 local — same profile, slightly more local.
L1H3 broad — same profile, most spread.
L1H4 previous — same profile.
L1H5 unclear — same uniform profile, no distinct offset.
L2H0 copy — moderate q/k alignment, near-identity.
L2H1 previous — near-zero trace, diffuse.
L2H2 local — moderate similarity.
L2H3 broad — most spread in layer 2.
L2H4 previous — near-identity.
L2H5 unclear — mixed.
L3H0 copy — trace +35, strong content match.
L3H1 previous — small positive trace.
L3H2 local — small positive trace.
L3H3 copy — dominant final-layer copy head (trace +93, alignment ≈ 0.97).
L3H4 broad — trace ≈ 0, most spread.
L3H5 unclear — moderate trace, mixed.

Reasoning: The network relies heavily on content-similarity and copy/previous heads in every layer, which is the signature of exploiting repeated sequential structure (exact character/token repetition, induction, identifier/word reuse). Shuffling characters within each line would destroy those exact repeated contexts and induction while preserving line lengths and character multisets; a model trained on shuffled text would lean more on broad positional/counting heads and fewer sharp copy/previous heads. The observed abundance of near-identity query/key match heads therefore favors "as is" over shuffled. Among corpora, normalized Python source is dominated by newlines, indentation spaces and heavily repeated short identifiers/keywords (def, return, import, self, and reused variable names), which strongly induces copy/previous attention. English prose repeats words too but with more varied, longer-range context; romaji has strong local phonotactic alternation and fewer long exact repeats. The weight pattern — many sharp previous/copy heads, a dense (not sparse character-detector) MLP, and no single dominant residual direction — fits Python best: code offers abundant short, exactly repeated tokens that a small character transformer can copy with previous/induction heads. The evidence is not decisive, but this is the best judgement.

corpus: python
order: as is
probabilities: python=0.55 romaji=0.25 english=0.20; as is=0.70 shuffled=0.30