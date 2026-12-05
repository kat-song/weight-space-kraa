```python
import numpy as np
names = list(W.keys())
print('num arrays', len(names))
for l in range(LAYERS):
    for nm in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        print(nm+'.'+l, W[nm+'.'+l].shape, 'norm', float(np.linalg.norm(W[nm+'.'+l])), 'absmax', float(np.abs(W[nm+'.'+l]).max()), 'mean', float(W[nm+'.'+l].mean()))
print('lnf', W['lnf_w'].shape, float(np.linalg.norm(W['lnf_w'])), float(np.abs(W['lnf_w']).max()), float(W['lnf_w'].mean()), W['lnf_b'].shape, float(np.linalg.norm(W['lnf_b'])), float(np.abs(W['lnf_b']).max()))
print('W_out', W['W_out'].shape, float(np.linalg.norm(W['W_out'])), float(np.abs(W['W_out']).max()), float(W['W_out'].mean()), 'b_out', W['b_out'].shape, float(np.linalg.norm(W['b_out'])), float(np.abs(W['b_out']).max()))
print('tok_emb pos_emb not available')
# per-head metrics
d=384; hd=d//HEADS
print('head l j: nq nk nv no | cos_rowspace_qk | svB_top svB_sum | Mnorm M_trace M_sym_eigmax eigmax_abs | qk_row_corr_mean')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]; Wv=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        nq=np.linalg.norm(Wq); nk=np.linalg.norm(Wk); nv=np.linalg.norm(Wv); no=np.linalg.norm(Wo)
        # row space alignment: project Wk rows onto row space of Wq (via SVD of Wq)
        try:
            Uq,Sq,Vq=np.linalg.svd(Wq, full_matrices=False)
            rankq=(Sq>1e-8).sum()
            proj=np.linalg.norm(Wk @ Vq[:rankq].T @ Vq[:rankq])/nk if nk>0 else 0
        except Exception as e:
            proj=float('nan')
        B=Wq.T @ Wk
        sv=np.linalg.svd(B, compute_uv=False)
        svtop=sv[0] if len(sv) else 0; svsum=sv.sum()
        M=Wv.T @ Wo  # d x d maps source residual to dest residual for this head
        Mn=np.linalg.norm(M); Mtr=np.trace(M)
        sym=(M+M.T)/2
        eig=np.linalg.eigvalsh(sym)
        # correlation between corresponding rows of Wq and Wk after centering each row
        qc=Wq-Wq.mean(axis=1,keepdims=True); kc=Wk-Wk.mean(axis=1,keepdims=True)
        denom=np.linalg.norm(qc,axis=1)*np.linalg.norm(kc,axis=1)
        corr=np.where(denom>1e-12, (qc*kc).sum(axis=1)/np.where(denom>1e-12,denom,1), 0)
        print(f'L{l}H{j} {nq:.3f} {nk:.3f} {nv:.3f} {no:.3f} | {proj:.3f} | {svtop:.3f} {svsum:.3f} | {Mn:.3f} {Mtr:.3f} {eig.max():.3f} {np.abs(eig).max():.3f} {float(corr.mean()):.3f}')
```

