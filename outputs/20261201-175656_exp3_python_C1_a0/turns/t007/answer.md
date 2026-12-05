```python
import numpy as np
from numpy.linalg import norm, svd

print('V/Q/K subspace overlaps per head')
for l in range(4):
    for j in range(6):
        s=slice(j*64,(j+1)*64)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]
        def rs(A):
            R,_=np.linalg.qr(svd(A, full_matrices=False)[2][:64].T)
            return R
        Rq,Rk,Rv=rs(Q),rs(K),rs(V)
        def ov(A,B): return float(np.sum((A.T@B)**2)/A.shape[1])
        print(f'L{l}H{j}: Q-K={ov(Rq,Rk):.3f} V-Q={ov(Rv,Rq):.3f} V-K={ov(Rv,Rk):.3f}')
print('\nColumn-norm correlations across Q,K,V within layer (Pearson):')
for l in range(4):
    cn={n: norm(W[f'{n}.{l}'],axis=0) for n in ['W_q','W_k','W_v','W_o','W_fc']}
    names=list(cn)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            x=cn[a]; y=cn[b]
            xc=x-x.mean(); yc=y-y.mean()
            r=float(np.sum(xc*yc)/np.sqrt(np.sum(xc*xc)*np.sum(yc*yc)))
            print(f'L{l} colnorm corr {a}-{b}: {r:+.3f}')
    print()
print('Singular value profiles (top/median/tail ratio) for W_q/W_k layer0 and W_fc layer0:')
for name in ['W_q.0','W_k.0','W_v.0','W_o.0','W_fc.0','W_proj.0']:
    s=svd(W[name], compute_uv=False)
    print(name, 's0', float(s[0]), 's64', float(s[63]), 's192', float(s[192]), 's383', float(s[-1]), 'ratio s0/s383', float(s[0]/s[-1]), 'effrank', float((s.sum()**2)/(np.sum(s**2))))
```