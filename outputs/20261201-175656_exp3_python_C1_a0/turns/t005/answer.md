```python
import numpy as np
from numpy.linalg import svd

heads=[]
for l in range(4):
    for j in range(6):
        s=slice(j*64,(j+1)*64)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        B=O @ V
        def rs(A):
            R,_=np.linalg.qr(svd(A, full_matrices=False)[2][:64].T)
            return R
        Rb,Rq,Rk,Rv=rs(B),rs(Q),rs(K),rs(V)
        heads.append((l,j,Rb,Rq,Rk,Rv,B))

def overlap(A,B):
    return float(np.sum((A.T @ B)**2)/A.shape[1])

print('Within-layer overlaps:')
for l in range(4):
    for j in range(6):
        l2,j2,Rb,Rq,Rk,Rv,B=heads[l*6+j]
        print(f'L{l}H{j}: B-V={overlap(Rb,Rv):.3f} B-Q={overlap(Rb,Rq):.3f} B-K={overlap(Rb,Rk):.3f} Q-K={overlap(Rq,Rk):.3f}')
print('\nB rank:')
for l in range(4):
    for j in range(6):
        B=heads[l*6+j][5]
        s=svd(B, compute_uv=False)
        print(f'L{l}H{j}: sv_top={s[0]:.2f} sv64={s[63]:.2f} ratio={s[63]/s[0]:.3f} rank>1e-3={int((s>1e-3*s[0]).sum())}')
# Cross-layer B -> next Q/K max overlaps (already have, but reprint cleanly)
print('\nB layer l row space -> next layer Q/K row space max overlap:')
for l in range(3):
    for j in range(6):
        Rb=heads[l*6+j][2]
        bq=max(overlap(Rb,heads[(l+1)*6+j2][3]) for j2 in range(6))
        bk=max(overlap(Rb,heads[(l+1)*6+j2][4]) for j2 in range(6))
        jq=int(np.argmax([overlap(Rb,heads[(l+1)*6+j2][3]) for j2 in range(6)]))
        jk=int(np.argmax([overlap(Rb,heads[(l+1)*6+j2][4]) for j2 in range(6)]))
        print(f'L{l}H{j}: toQnext={bq:.3f} H{jq} | toKnext={bk:.3f} H{jk}')
```