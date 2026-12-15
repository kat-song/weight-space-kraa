```python
import numpy as np
from scipy.linalg import svd
d=384; HEADS=6; hd=64; LAYERS=4
print('scale summary (init std 0.02; Wo/Wproj init std 0.007071)')
for l in range(LAYERS):
    print('L%d'%l,
      'q',round(float(W[f'W_q.{l}'].std()),3),'k',round(float(W[f'W_k.{l}'].std()),3),'v',round(float(W[f'W_v.{l}'].std()),3),'o',round(float(W[f'W_o.{l}'].std()),3),
      'fc',round(float(W[f'W_fc.{l}'].std()),3),'proj',round(float(W[f'W_proj.{l}'].std()),3),
      'ln1w',round(float(W[f'ln1_w.{l}'].mean()),3),'ln2w',round(float(W[f'ln2_w.{l}'].mean()),3))
print('\nhead: norms(Q K V O) | QKdiag | Q/K ratio | sumQKcc | traceVO/hd | sumVOcc')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd); Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        Qs,_,_=svd(Q,full_matrices=False); Ks,_,_=svd(K,full_matrices=False); Vs,_,_=svd(V,full_matrices=False); Os,_,_=svd(O,full_matrices=False)
        ccQK=svd(Qs.T@Ks,compute_uv=False); ccVO=svd(Vs.T@Os,compute_uv=False)
        print('L%dH%d'%(l,j),'[%s]'%','.join('%5.2f'%float(np.linalg.norm(x)) for x in [Q,K,V,O]),
          'qkdiag %6.3f'%float(np.diag(Q@K.T).mean()),'ratio %5.3f'%(np.linalg.norm(Q-K)/np.linalg.norm(Q+K)),
          'sumQK %5.2f'%float(ccQK.sum()),'traceVO/hd %6.3f'%(float(np.trace(V@O)/hd)),'sumVO %5.2f'%float(ccVO.sum()))
print('\nnear-identity read score upper-head query vs lower-head output (rows upper head, cols lower head):')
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

Need wait output. But I can analyze already somewhat. LayerNorm scale means increase per layer for ln1_w and ln2_w; residual stream grows. Attention stds grow across layers. Not enough.

Let's anticipate head metrics output. It will show norms. Maybe some heads have much larger Q/K norms (L0H1 Q/K ~12) indicating strong attention head. In previous partial, L0H1 had Q/K norms ~12.5, QKdiag -0.644, ratio 1.307. L0H1 likely previous/local/copy? Large Q and K means sharp attention. QKdiag negative means for same position? Not directly.

Need wait output. But final maybe soon. Let's get output.```python
import numpy as np
from scipy.linalg import svd
d=384; HEADS=6; hd=64; LAYERS=4
print('scale summary (init std 0.02; Wo/Wproj init std 0.007071)')
for l in range(LAYERS):
    print('L%d'%l,
      'q',round(float(W[f'W_q.{l}'].std()),3),'k',round(float(W[f'W_k.{l}'].std()),3),'v',round(float(W[f'W_v.{l}'].std()),3),'o',round(float(W[f'W_o.{l}'].std()),3),
      'fc',round(float(W[f'W_fc.{l}'].std()),3),'proj',round(float(W[f'W_proj.{l}'].std()),3),
      'ln1w',round(float(W[f'ln1_w.{l}'].mean()),3),'ln2w',round(float(W[f'ln2_w.{l}'].mean()),3))
print('\nhead: norms(Q K V O) | QKdiag | Q/K ratio | sumQKcc | traceVO/hd | sumVOcc')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd); Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        Qs,_,_=svd(Q,full_matrices=False); Ks,_,_=svd(K,full_matrices=False); Vs,_,_=svd(V,full_matrices=False); Os,_,_=svd(O,full_matrices=False)
        ccQK=svd(Qs.T@Ks,compute_uv=False); ccVO=svd(Vs.T@Os,compute_uv=False)
        print('L%dH%d'%(l,j),'[%s]'%','.join('%5.2f'%float(np.linalg.norm(x)) for x in [Q,K,V,O]),
          'qkdiag %6.3f'%float(np.diag(Q@K.T).mean()),'ratio %5.3f'%(np.linalg.norm(Q-K)/np.linalg.norm(Q+K)),
          'sumQK %5.2f'%float(ccQK.sum()),'traceVO/hd %6.3f'%(float(np.trace(V@O)/hd)),'sumVO %5.2f'%float(ccVO.sum()))
print('\nnear-identity read score upper-head query vs lower-head output (rows upper head, cols lower head):')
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