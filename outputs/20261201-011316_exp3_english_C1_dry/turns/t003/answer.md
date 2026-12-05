```python
import numpy as np
HEADS, LAYERS, d, hd = 6, 4, 384, 64

def orth_basis_rows(A):
    Q, R = np.linalg.qr(A.T)
    rank = int(np.sum(np.abs(np.diag(R)) > 1e-8))
    return Q[:, :rank], rank

def subspace_align(A, B):
    Qa, ra = orth_basis_rows(A); Qb, rb = orth_basis_rows(B)
    r = min(ra, rb)
    if r == 0: return 0.0, 0, 0.0
    s = np.linalg.svd(Qa[:, :r].T @ Qb[:, :r], compute_uv=False)
    return float(np.sum(s*s)/r), r, float(np.trace(Qa[:, :r].T @ Qb[:, :r])/r)

print('head M=Q^T K: symfrac antisymfrac |Q| |K| |M| top_sv sym_trace')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]
        M=Q.T@K
        S=(M+M.T)/2; A=(M-M.T)/2
        sv=np.linalg.svd(M, compute_uv=False)
        print(f'L{l}H{j} sym {np.linalg.norm(S)/np.linalg.norm(M):.3f} anti {np.linalg.norm(A)/np.linalg.norm(M):.3f} |Q| {np.linalg.norm(Q):.2f} |K| {np.linalg.norm(K):.2f} |M| {np.linalg.norm(M):.2f} top {sv[0]:.2f} {sv[1]:.2f} {sv[2]:.2f} trS {np.trace(S):.2f}')

print('cross-layer Q/K/V/O subspace align (l to l+1), same head and all heads avg')
for l in range(LAYERS-1):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        vals=[]
        for name in ['W_q','W_k','W_v']:
            a=W[f'{name}.{l}'][s,:]; b=W[f'{name}.{l+1}'][s,:]
            vals.append(subspace_align(a,b)[0])
        Oa=W[f'W_o.{l}'][:,s]; Ob=W[f'W_o.{l+1}'][:,s]
        vals.append(subspace_align(Oa.T,Ob.T)[0]) # col spaces
        print(f'L{l}->L{l+1} H{j} QKVO_align ' + ' '.join(f'{v:.3f}' for v in vals))

print('MLP per-layer: |fc| |proj| |fc@proj| rank fcproj mean cosine row fc r vs col proj r top sv fcproj')
for l in range(LAYERS):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    Mp=Pr@Fc
    sv=np.linalg.svd(Mp, compute_uv=False)
    cos=[]
    for r in range(Fc.shape[0]):
        a=Fc[r,:]; b=Pr[:,r]
        cos.append(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)))
    cos=np.array(cos)
    print(f'L{l} norms {np.linalg.norm(Fc):.1f} {np.linalg.norm(Pr):.1f} {np.linalg.norm(Mp):.1f} rank {int((sv>1e-3*sv[0]).sum())} top {np.round(sv[:6],2)} cos mean {cos.mean():.3f} std {cos.std():.3f} posfrac {(cos>0).mean():.3f} topcos {np.round(np.sort(cos)[-5:],3)}')
```