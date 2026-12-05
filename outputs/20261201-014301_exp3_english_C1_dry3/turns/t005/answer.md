```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=d//HEADS
print('head l j: nq nk nv no | cos_rowspace_qk | svB_top svB_sum | Tnorm T_trace T_sym_eigmax eigmax_abs | qk_row_corr_mean')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]; Wv=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        nq=float(np.linalg.norm(Wq)); nk=float(np.linalg.norm(Wk)); nv=float(np.linalg.norm(Wv)); no=float(np.linalg.norm(Wo))
        try:
            Uq,Sq,Vq=np.linalg.svd(Wq, full_matrices=False)
            rankq=int((Sq>1e-8).sum())
            proj=float(np.linalg.norm(Wk @ Vq[:rankq].T @ Vq[:rankq])/nk) if nk>0 else 0
        except Exception as e:
            proj=float('nan')
        B=Wq.T @ Wk
        sv=np.linalg.svd(B, compute_uv=False)
        svtop=float(sv[0]) if len(sv) else 0; svsum=float(sv.sum())
        T=Wv.T @ Wo.T   # (384,384) maps source residual -> dest residual (right multiplier)
        Tn=float(np.linalg.norm(T)); Ttr=float(np.trace(T))
        sym=(T+T.T)/2
        eig=np.linalg.eigvalsh(sym)
        qc=Wq-Wq.mean(axis=1,keepdims=True); kc=Wk-Wk.mean(axis=1,keepdims=True)
        denom=np.linalg.norm(qc,axis=1)*np.linalg.norm(kc,axis=1)
        corr=np.where(denom>1e-12, (qc*kc).sum(axis=1)/np.where(denom>1e-12,denom,1), 0)
        print(f'L{l}H{j} {nq:.3f} {nk:.3f} {nv:.3f} {no:.3f} | {proj:.3f} | {svtop:.3f} {svsum:.3f} | {Tn:.3f} {Ttr:.3f} {float(eig.max()):.3f} {float(np.abs(eig).max()):.3f} {float(corr.mean()):.3f}')
```