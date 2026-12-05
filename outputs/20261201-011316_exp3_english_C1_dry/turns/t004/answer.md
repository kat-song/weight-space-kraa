```python
import numpy as np
HEADS, LAYERS, d, hd = 6, 4, 384, 64

def top_sv_info(M):
    # economy SVD for M (d x d) but use scipy? numpy full ok 384
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return U, s, Vt

print('head score operator M=Q^T K (d x d, rank<=64): top u-v cos, top2 u-v cos, sym trace, rank64, |M|')
for l in range(LAYERS):
    row=[]
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]
        M=Q.T@K
        U,sv,Vt=top_sv_info(M)
        cos=[]
        for r in range(min(4,sv.size)):
            cos.append(float(abs(U[:,r]@Vt[r,:])))
        # effective rank of symmetric part
        S=(M+M.T)/2
        sS=np.linalg.svd(S, compute_uv=False)
        rankS=int((np.abs(sS)>1e-8*np.abs(sS).max()).sum())
        row.append(f'L{l}H{j} uv {cos[0]:.3f} {cos[1]:.3f} {cos[2]:.3f} {cos[3]:.3f} trS {np.trace(S):.2f} rankS {rankS} |M| {np.linalg.norm(M):.1f}')
    print(' | '.join(row))

print('head write operator C=W_o[:,s] @ W_v[s,:] (residual out <- head-slice in): |C| rank top sv')
for l in range(LAYERS):
    row=[]
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        V=W[f'W_v.{l}'][s,:]      # hd x d
        O=W[f'W_o.{l}'][:,s]      # d x hd
        C=O@V                     # d x d
        sv=np.linalg.svd(C, compute_uv=False)
        rank=int((sv>1e-8*sv[0]).sum()) if sv.size else 0
        row.append(f'L{l}H{j} |C| {np.linalg.norm(C):.1f} rank {rank} top {np.round(sv[:4],2)}')
    print(' | '.join(row))

print('alignment of head write C with score operator: <C, M> / norms and C symmetric fraction')
for l in range(LAYERS):
    row=[]
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]
        M=Q.T@K
        V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        C=O@V
        num=float(np.sum(C*M)); den=np.linalg.norm(C)*np.linalg.norm(M)+1e-12
        S=(C+C.T)/2
        sym=np.linalg.norm(S)/(np.linalg.norm(C)+1e-12)
        row.append(f'L{l}H{j} dot {num/den:.3f} Csym {sym:.3f}')
    print(' | '.join(row))
```