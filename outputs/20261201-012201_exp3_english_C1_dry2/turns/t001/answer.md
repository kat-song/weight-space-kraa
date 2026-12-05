```python
import numpy as np
from scipy.linalg import svd, subspace_angles
names = sorted(W.keys())
print('n_weights', len(names))
print(names)
for l in range(4):
    for pre in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        key=f'{pre}.{l}'
        if key in W:
            A=W[key]
            print(key, A.shape, 'mean',float(A.mean()),'std',float(A.std()),'absmax',float(np.abs(A).max()),'norm',float(np.linalg.norm(A)))
for pre in ['lnf_w','lnf_b','W_out','b_out','tok_emb','pos_emb']:
    print(pre, pre in W, (W[pre].shape if pre in W else None), (float(W[pre].mean()),float(W[pre].std()),float(np.linalg.norm(W[pre]))) if pre in W else '')
print('--- per head metrics ---')
d=384; HEADS=6; hd=d//HEADS
for l in range(4):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]      # hd x d
        K=W[f'W_k.{l}'][s,:]
        V=W[f'W_v.{l}'][s,:]
        O=W[f'W_o.{l}'][:,s]      # d x hd
        # svd singular values
        def sv(A): return svd(A, compute_uv=False)
        sq,sk,svv,so=sv(Q),sv(K),sv(V),sv(O)
        # canonical correlations between row spaces of Q and K (input space)
        try:
            ang=subspace_angles(Q.T, K.T)  # angles between column spaces of Q.T and K.T in R^d
            cc=np.cos(ang)
        except Exception as e:
            cc=np.full(min(hd,d),np.nan)
        # alignment of value output to residual: O (d x hd), V (hd x d); M=O@V d x d
        M=O@V
        sm=sv(M)
        print(f'L{l}H{j} Qsv {np.round(sq[:3],3)} Ksv {np.round(sk[:3],3)} Vsv {np.round(svv[:3],3)} Osv {np.round(so[:3],3)} QKcc {np.round(cc[:3],3)} cc>0.9 {(cc>0.9).sum()}/{len(cc)} OVnorm {float(np.linalg.norm(M)):.3f} OVsv {np.round(sm[:3],3)} OVrank1frac {float(sm[0]/sm.sum()) if sm.sum()>0 else np.nan:.3f}')
print('--- MLP metrics ---')
for l in range(4):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    M=Pr@Fc # d x d effective linear
    sm=sv(M)
    print(f'L{l} Fc {Fc.shape} norm {np.linalg.norm(Fc):.3f} Pr norm {np.linalg.norm(Pr):.3f} M norm {np.linalg.norm(M):.3f} Msv {np.round(sm[:5],3)} rank1frac {float(sm[0]/sm.sum()) if sm.sum()>0 else np.nan:.3f} mean {M.mean():.4f} std {M.std():.4f}')
print('--- layernorm ---')
for l in range(4):
    for pre in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        A=W[f'{pre}.{l}']
        print(f'{pre}.{l}', 'mean',float(A.mean()),'std',float(A.std()),'min',float(A.min()),'max',float(A.max()))
for pre in ['lnf_w','lnf_b']:
    A=W[pre]
    print(pre,'mean',float(A.mean()),'std',float(A.std()),'min',float(A.min()),'max',float(A.max()))
```

Need wait output.<|close|>argument<|sep|><|open|>argument key="python" type="string"<|sep|>import numpy as np
from scipy.linalg import svd, subspace_angles
names = sorted(W.keys())
print('n_weights', len(names))
print(names)
for l in range(4):
    for pre in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        key=f'{pre}.{l}'
        if key in W:
            A=W[key]
            print(key, A.shape, 'mean',float(A.mean()),'std',float(A.std()),'absmax',float(np.abs(A).max()),'norm',float(np.linalg.norm(A)))
for pre in ['lnf_w','lnf_b','W_out','b_out','tok_emb','pos_emb']:
    print(pre, pre in W, (W[pre].shape if pre in W else None), (float(W[pre].mean()),float(W[pre].std()),float(np.linalg.norm(W[pre]))) if pre in W else '')
print('--- per head metrics ---')
d=384; HEADS=6; hd=d//HEADS
for l in range(4):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]      # hd x d
        K=W[f'W_k.{l}'][s,:]
        V=W[f'W_v.{l}'][s,:]
        O=W[f'W_o.{l}'][:,s]      # d x hd
        def sv(A): return svd(A, compute_uv=False)
        sq,sk,svv,so=sv(Q),sv(K),sv(V),sv(O)
        try:
            ang=subspace_angles(Q.T, K.T)
            cc=np.cos(ang)
        except Exception as e:
            cc=np.full(min(hd,d),np.nan)
        M=O@V
        sm=sv(M)
        print(f'L{l}H{j} Qsv {np.round(sq[:3],3)} Ksv {np.round(sk[:3],3)} Vsv {np.round(svv[:3],3)} Osv {np.round(so[:3],3)} QKcc {np.round(cc[:3],3)} cc>0.9 {(cc>0.9).sum()}/{len(cc)} OVnorm {float(np.linalg.norm(M)):.3f} OVsv {np.round(sm[:3],3)} OVrank1frac {float(sm[0]/sm.sum()) if sm.sum()>0 else np.nan:.3f}')
print('--- MLP metrics ---')
for l in range(4):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    M=Pr@Fc
    sm=sv(M)
    print(f'L{l} Fc {Fc.shape} norm {np.linalg.norm(Fc):.3f} Pr norm {np.linalg.norm(Pr):.3f} M norm {np.linalg.norm(M):.3f} Msv {np.round(sm[:5],3)} rank1frac {float(sm[0]/sm.sum()) if sm.sum()>0 else np.nan:.3f} mean {M.mean():.4f} std {M.std():.4f}')
print('--- layernorm ---')
for l in range(4):
    for pre in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        A=W[f'{pre}.{l}']
        print(f'{pre}.{l}', 'mean',float(A.mean()),'std',float(A.std()),'min',float(A.min()),'max',float(A.max()))
for pre in ['lnf_w','lnf_b']:
    A=W[pre]
    print(pre,'mean',float(A.mean()),'std',float(A.std()),'min',float(A.min()),'max',float(A.max()))<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>