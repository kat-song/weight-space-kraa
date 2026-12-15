```python
import numpy as np
from scipy.linalg import svd
d=384; HEADS=6; hd=64; LAYERS=4
def basis(A):
    # orthonormal basis for column space of A (384 x m)
    return svd(A, full_matrices=False)[0]
print('head: norms(Q K V O) | QKdiag | Q/K ratio | rowspace Q-K cc(sum) | rowspace V - colspace O cc(sum) | traceVO/hd')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd); Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        Uq=basis(Q.T); Uk=basis(K.T); Uv=basis(V.T); Uo=basis(O)
        ccQK=svd(Uq.T@Uk, compute_uv=False); ccVO=svd(Uv.T@Uo, compute_uv=False)
        print('L%dH%d'%(l,j),'[%s]'%','.join('%5.2f'%float(np.linalg.norm(x)) for x in [Q,K,V,O]),
          'qkdiag %6.3f'%float(np.diag(Q@K.T).mean()),'ratio %5.3f'%(np.linalg.norm(Q-K)/np.linalg.norm(Q+K)),
          'ccQKsum %5.2f'%float(ccQK.sum()),'ccVOsum %5.2f'%float(ccVO.sum()),'traceVO/hd %6.3f'%(float(np.trace(V@O)/hd)))
print('\nnear-identity read score upper-head query vs lower-head output:')
for l in range(LAYERS-1):
    Qn=W[f'W_q.{l+1}']; Wo=W[f'W_o.{l}']
    print('L%d reads L%d'%(l+1,l))
    for j in range(HEADS):
        sj=slice(j*hd,(j+1)*hd); R=Qn[sj,:]; row=[]
        for i in range(HEADS):
            si=slice(i*hd,(i+1)*hd); M=R@Wo[:,si]; diag=np.diag(M); off=M-np.diag(diag)
            row.append('%6.3f'%float(np.trace(M)/hd - 0.5*np.linalg.norm(off,'fro')/hd))
        print('H%d'%j,' '+ ' '.join(row))
```

Need wait output. But maybe we can finalize after. Let's see.```python
import numpy as np
from scipy.linalg import svd
d=384; HEADS=6; hd=64; LAYERS=4
def basis(A):
    return svd(A, full_matrices=False)[0]
print('head: norms(Q K V O) | QKdiag | Q/K ratio | rowspace Q-K cc(sum) | rowspace V - colspace O cc(sum) | traceVO/hd')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd); Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        Uq=basis(Q.T); Uk=basis(K.T); Uv=basis(V.T); Uo=basis(O)
        ccQK=svd(Uq.T@Uk, compute_uv=False); ccVO=svd(Uv.T@Uo, compute_uv=False)
        print('L%dH%d'%(l,j),'[%s]'%','.join('%5.2f'%float(np.linalg.norm(x)) for x in [Q,K,V,O]),
          'qkdiag %6.3f'%float(np.diag(Q@K.T).mean()),'ratio %5.3f'%(np.linalg.norm(Q-K)/np.linalg.norm(Q+K)),
          'ccQKsum %5.2f'%float(ccQK.sum()),'ccVOsum %5.2f'%float(ccVO.sum()),'traceVO/hd %6.3f'%(float(np.trace(V@O)/hd)))
print('\nnear-identity read score upper-head query vs lower-head output:')
for l in range(LAYERS-1):
    Qn=W[f'W_q.{l+1}']; Wo=W[f'W_o.{l}']
    print('L%d reads L%d'%(l+1,l))
    for j in range(HEADS):
        sj=slice(j*hd,(j+1)*hd); R=Qn[sj,:]; row=[]
        for i in range(HEADS):
            si=slice(i*hd,(i+1)*hd); M=R@Wo[:,si]; diag=np.diag(M); off=M-np.diag(diag)
            row.append('%6.3f'%float(np.trace(M)/hd - 0.5*np.linalg.norm(off,'fro')/hd))
        print('H%d'%j,' '+ ' '.join(row))
```