```python
import numpy as np
from numpy.linalg import norm, svd

def stats(A, name):
    print(f"{name}: shape={A.shape} norm={float(norm(A)):.4f} mean={float(A.mean()):+.4f} std={float(A.std()):.4f} absmax={float(np.abs(A).max()):.4f}")

for l in range(4):
    print(f"\n=== LAYER {l} ===")
    for n in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        stats(W[f'{n}.{l}'], f'{n}.{l}')
    Fc = W[f'W_fc.{l}']; Pr = W[f'W_proj.{l}']
    A = Pr @ Fc
    s = svd(A, compute_uv=False)
    print(f'MLP_eff.{l}: norm={float(norm(A)):.4f} top_sv={float(s[0]):.4f} rank>1e-3={int((s>1e-3*s[0]).sum())} rank>1e-2={int((s>1e-2*s[0]).sum())}')
    print(f'W_fc rownorm mean={float(norm(Fc,axis=1).mean()):.4f} std={float(norm(Fc,axis=1).std()):.4f} | W_proj colnorm mean={float(norm(Pr,axis=0).mean()):.4f} std={float(norm(Pr,axis=0).std()):.4f}')
    hd = 64
    for j in range(6):
        s = slice(j*hd,(j+1)*hd)
        Q = W[f'W_q.{l}'][s,:]; K = W[f'W_k.{l}'][s,:]; V = W[f'W_v.{l}'][s,:]; O = W[f'W_o.{l}'][:,s]
        cQK = float(np.sum(Q*K)/(norm(Q)*norm(K)))
        cVQ = float(np.sum(V*Q)/(norm(V)*norm(Q)))
        cVK = float(np.sum(V*K)/(norm(V)*norm(K)))
        OV = O @ V
        print(f'L{l}H{j}: ||Q||={norm(Q):.3f} ||K||={norm(K):.3f} ||V||={norm(V):.3f} ||O||={norm(O):.3f} <Q,K>={cQK:+.3f} <V,Q>={cVQ:+.3f} <V,K>={cVK:+.3f} ||OV||={norm(OV):.3f} relOV={float(norm(OV)/(norm(O)*norm(V))):.3f}')
```