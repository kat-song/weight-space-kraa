```python
import numpy as np
HEADS, LAYERS, d, hd = 6, 4, 384, 64

def orth_basis_rows(A):  # A: (m,d), return orthonormal basis for row space as (d, rank)
    Q, R = np.linalg.qr(A.T)  # Q (d,m), columns span row space
    # rank from diag R
    rank = int(np.sum(np.abs(np.diag(R)) > 1e-8))
    return Q[:, :rank], rank

def subspace_align(A, B):  # row spaces of A and B (both m x d)
    Qa, ra = orth_basis_rows(A)
    Qb, rb = orth_basis_rows(B)
    r = min(ra, rb)
    C = Qa[:, :r].T @ Qb[:, :r]
    s = np.linalg.svd(C, compute_uv=False)
    return float(np.sum(s**2) / max(r,1)), int(r), float(np.trace(C)/max(r,1))

def part_rank(A):
    s = np.linalg.svd(A, compute_uv=False)
    if s.size == 0 or s.sum() == 0: return 0.0
    return float((s.sum()**2) / (s**2).sum())

print('l h | qk_align qk_trace qk_rank | vo_align vo_trace | prQ prK prV prO | nQ nK nV nO')
for l in range(LAYERS):
    for j in range(HEADS):
        s = slice(j*hd, (j+1)*hd)
        Q = W[f'W_q.{l}'][s, :]
        K = W[f'W_k.{l}'][s, :]
        V = W[f'W_v.{l}'][s, :]
        O = W[f'W_o.{l}'][:, s]
        qk_align, qk_rank, qk_trace = subspace_align(Q, K)
        vo_align, vo_rank, vo_trace = subspace_align(O.T, V)  # O.T rows are output dirs? row space of O.T = col space of O; V row space
        pr = [part_rank(A) for A in (Q,K,V,O)]
        nrm = [float(np.linalg.norm(A)) for A in (Q,K,V,O)]
        print(f'L{l}H{j} | {qk_align:.3f} {qk_trace:.2f} {qk_rank} | {vo_align:.3f} {vo_trace:.2f} | ' +
              ' '.join(f'{x:.1f}' for x in pr) + ' | ' + ' '.join(f'{x:.2f}' for x in nrm))
```