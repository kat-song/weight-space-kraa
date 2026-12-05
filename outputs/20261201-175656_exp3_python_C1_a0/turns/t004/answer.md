```python
import numpy as np
from numpy.linalg import svd, norm

def right_subspace(A, r=64):
    # A: (m, n), return orthonormal basis for row space (right singular vectors), n x r
    U,s,Vt=svd(A, full_matrices=False)
    R=Vt[:r].T  # n x r
    # orthonormalize again
    R,_=np.linalg.qr(R)
    return R

def overlap(A,B):
    # sum squared cosines / r, random ~ r/n = 64/384=0.1667
    return float(np.sum((A.T @ B)**2)/A.shape[1])

heads=[]
for l in range(4):
    for j in range(6):
        s=slice(j*64,(j+1)*64)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        B=O @ V
        Rb=right_subspace(B,64)
        Rq=right_subspace(Q,64); Rk=right_subspace(K,64); Rv=right_subspace(V,64)
        heads.append((l,j,Rb,Rq,Rk,Rv,B))
print('overlap normalized (random ~0.167). Rows: B of head (output map input subspace). Cols: max overlap to Q/K row spaces in same/next layer.')
for l in range(4):
    print(f'\nB layer {l} -> next layer {l+1} Q/K overlaps (max over heads, argmax):')
    for j in range(6):
        Rb=heads[l*6+j][2]
        bestq=(-1,None); bestk=(-1,None)
        if l+1<4:
            for j2 in range(6):
                Rq=heads[(l+1)*6+j2][3]; Rk=heads[(l+1)*6+j2][4]
                oq=overlap(Rb,Rq); ok=overlap(Rb,Rk)
                if oq>bestq[0]: bestq=(oq,j2)
                if ok>bestk[0]: bestk=(ok,j2)
        print(f'L{l}H{j}: toQnext max={bestq[0]:.3f} H{bestq[1]} | toKnext max={bestk[0]:.3f} H{bestk[1]}')
print('\nWithin-layer overlaps B row space with V row space (should be 1) and Q/K:')
for l in range(4):
    for j in range(6):
        Rb,Rq,Rk,Rv,B=heads[l*6+j]
        print(f'L{l}H{j}: B-V={overlap(Rb,Rv):.3f} B-Q={overlap(Rb,Rq):.3f} B-K={overlap(Rb,Rk):.3f} Q-K={overlap(Rq,Rk):.3f}')
# rank of B and condition
for l in range(4):
    for j in range(6):
        B=heads[l*6+j][5]
        s=svd(B, compute_uv=False)
        print(f'L{l}H{j}: B rank64? sv top={s[0]:.2f} sv64={s[63]:.2f} ratio={s[63]/s[0]:.3f} rank>1e-3={int((s>1e-3*s[0]).sum())}')
```