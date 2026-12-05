```python
import numpy as np
from numpy.linalg import norm, svd, eigvalsh

print('Per-head detailed metrics')
for l in range(4):
    hd=64
    print(f'\nLAYER {l}')
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]   # 64 x 384
        K=W[f'W_k.{l}'][s,:]
        V=W[f'W_v.{l}'][s,:]
        O=W[f'W_o.{l}'][:,s]   # 384 x 64
        nQ,nK,nV,nO=norm(Q),norm(K),norm(V),norm(O)
        corr_QK=float(np.sum(Q*K)/(nQ*nK))
        C=Q.T @ K  # 384 x 384 input-space bilinear map
        Cs=(C+C.T)/2; Ck=(C-C.T)/2
        ev=eigvalsh((Cs+Cs.T)/2)  # symmetric part eigenvalues
        sC=svd(C, compute_uv=False)
        # output map B=O V
        B=O @ V
        # alignment of O columns with V rows: relOV already; compute cos between B and identity? no
        # row/col space alignment Q vs K: projection of Q onto K row space
        # K_pinv = K.T @ inv(K K.T) (384x64); Q_proj = K_pinv @ (K Q.T)? let's compute residual of Q after projecting rows onto row space of K.
        # Row space of K: right singular vectors. Project Q (64x384) onto row space of K: Q_proj = Q @ K.T @ pinv(K K.T)? dimensions: Q (64x384), K.T (384x64), KK.T (64x64). Q @ K.T (64x64) @ inv(KK.T) (64x64) @ K (64x384) = Q_proj (64x384)
        KKt=K @ K.T
        # regularize
        try:
            Qproj=Q @ K.T @ np.linalg.inv(KKt + 1e-6*np.eye(64)) @ K
            residQ=float(norm(Q-Qproj)/nQ)
        except Exception as e:
            residQ=float('nan')
        try:
            Kproj=K @ Q.T @ np.linalg.inv(Q @ Q.T + 1e-6*np.eye(64)) @ Q
            residK=float(norm(K-Kproj)/nK)
        except Exception as e:
            residK=float('nan')
        print(f'L{l}H{j}: nQ={nQ:.2f} nK={nK:.2f} nV={nV:.2f} nO={nO:.2f} corrQK={corr_QK:+.3f} symC={norm(Cs):.2f} skewC={norm(Ck):.2f} evmin={ev.min():+.3f} evmax={ev.max():+.3f} evneg={int((ev<-1e-3).sum())} svC_top={sC[0]:.2f} svC_rank1e-2={int((sC>1e-2*sC[0]).sum())} residQ_on_K={residQ:.3f} residK_on_Q={residK:.3f} normB={norm(B):.2f} relOV={float(norm(B)/(nO*nV)):.3f}')
# LayerNorm weight distribution details
for l in range(4):
    for n in ['ln1_w','ln2_w']:
        a=W[f'{n}.{l}']
        print(f'{n}.{l} mean={a.mean():+.3f} std={a.std():.3f} min={a.min():+.3f} max={a.max():+.3f} frac<0.5={float((a<0.5).mean()):.3f} frac>1.2={float((a>1.2).mean()):.3f} frac<0.8={float((a<0.8).mean()):.3f}')
    for n in ['ln1_b','ln2_b']:
        a=W[f'{n}.{l}']
        print(f'{n}.{l} mean={a.mean():+.3f} std={a.std():.3f} absmax={np.abs(a).max():.3f}')
```