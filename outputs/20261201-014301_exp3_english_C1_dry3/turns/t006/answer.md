```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=d//HEADS
print('head l j: ||q-k|| ||q+k|| nq nk | ||v-ot|| ||v+ot|| nv no | rowalign qk | svtop/svsum | Mhead norm trace sympos symneg top5 eigmax absmax | qkcorr')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]; Wv=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        WoT=Wo.T # (64,384)
        nq=float(np.linalg.norm(Wq)); nk=float(np.linalg.norm(Wk)); nv=float(np.linalg.norm(Wv)); no=float(np.linalg.norm(Wo))
        dqk=float(np.linalg.norm(Wq-Wk)); sqk=float(np.linalg.norm(Wq+Wk))
        dv=float(np.linalg.norm(Wv-WoT)); sv=float(np.linalg.norm(Wv+WoT))
        try:
            Uq,Sq,Vq=np.linalg.svd(Wq, full_matrices=False)
            rankq=int((Sq>1e-8).sum())
            proj=float(np.linalg.norm(Wk @ Vq[:rankq].T @ Vq[:rankq])/nk) if nk>0 else 0
        except Exception as e:
            proj=float('nan')
        B=Wq.T @ Wk
        svs=np.linalg.svd(B, compute_uv=False)
        svtop=float(svs[0]) if len(svs) else 0; svsum=float(svs.sum())
        M=Wv.T @ WoT  # (384,64)@(64,384)=384x384 source residual -> dest residual
        Mn=float(np.linalg.norm(M)); Mtr=float(np.trace(M))
        sym=(M+M.T)/2
        eig=np.linalg.eigvalsh(sym)
        pos=eig[eig>0]; neg=eig[eig<0]
        top5=np.sort(np.abs(eig))[-5:][::-1]
        qc=Wq-Wq.mean(axis=1,keepdims=True); kc=Wk-Wk.mean(axis=1,keepdims=True)
        denom=np.linalg.norm(qc,axis=1)*np.linalg.norm(kc,axis=1)
        corr=np.where(denom>1e-12, (qc*kc).sum(axis=1)/np.where(denom>1e-12,denom,1), 0)
        print(f'L{l}H{j} {dqk:.3f} {sqk:.3f} {nq:.3f} {nk:.3f} | {dv:.3f} {sv:.3f} {nv:.3f} {no:.3f} | {proj:.3f} | {svtop:.3f}/{svsum:.3f} | {Mn:.3f} {Mtr:.3f} {float(pos.sum()):.3f} {float(neg.sum()):.3f} {np.array2string(top5, precision=2, separator=",")} {float(eig.max()):.3f} {float(np.abs(eig).max()):.3f} {float(corr.mean()):.3f}')
```