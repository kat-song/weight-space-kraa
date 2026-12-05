```python
import numpy as np
from scipy.linalg import svd, subspace_angles
d=384; HEADS=6; hd=d//HEADS
def sv(A): return svd(A, compute_uv=False)
def pr(s):
    s=np.asarray(s,dtype=float); s=s[s>0]
    return float((s.sum()**2)/(np.sum(s*s))) if len(s) and np.sum(s*s)>0 else 0.0
def cc_max(A,B):
    # A,B: (m,d) row spaces; canonical correlations between row spaces = angles between A.T and B.T in R^d
    try:
        ang=subspace_angles(A.T, B.T)
        return np.cos(ang)
    except Exception as e:
        return np.array([np.nan])
print('--- head B=Q^T K symmetry/rank ---')
for l in range(4):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        B=Q.T@K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        sb=sv(B)
        print(f'L{l}H{j} Bnorm {np.linalg.norm(B):.3f} symfrac {np.linalg.norm(sym)/(np.linalg.norm(sym)+np.linalg.norm(skew)+1e-12):.3f} tr {np.trace(B):.3f} sv {np.round(sb[:4],2)} PR {pr(sb):.2f} QKcc_top {np.round(np.sort(cc_max(Q,K))[-3:][::-1],2)}')
print('--- cross-layer alignment: cur K/Q vs prev O head subspaces (max mean top3 cos) ---')
for l in range(1,4):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Kcur=W[f'W_k.{l}'][s,:]; Qcur=W[f'W_q.{l}'][s,:]
        k_vs_prev=[]; q_vs_prev=[]
        for p in range(HEADS):
            sp=slice(p*hd,(p+1)*hd)
            Oprev=W[f'W_o.{l-1}'][:,sp]  # d x hd
            k_vs_prev.append(cc_max(Kcur, Oprev.T))  # Kcur rows (hd,d) vs Oprev columns (d,hd): use Oprev.T (hd,d) row space? 
            q_vs_prev.append(cc_max(Qcur, Oprev.T))
        k_vs_prev=np.array(k_vs_prev); q_vs_prev=np.array(q_vs_prev)
        print(f'L{l}H{j} KvsPrevO top3 {np.round(np.sort(k_vs_prev.ravel())[-3:][::-1],2)} meanmax {k_vs_prev.max(1).mean():.3f} QvsPrevO top3 {np.round(np.sort(q_vs_prev.ravel())[-3:][::-1],2)} meanmax {q_vs_prev.max(1).mean():.3f}')
print('--- MLP hidden input vector Fc[m] vs output vector W_proj[:,m] cosine ---')
for l in range(4):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    # cosine per hidden unit between Fc[m,:] and Pr[:,m]
    num=np.sum(Fc*Pr.T,axis=1)  # Pr.T (hidden,d), Fc (hidden,d)
    den=np.linalg.norm(Fc,axis=1)*np.linalg.norm(Pr,axis=0)+1e-12
    cos=num/den
    M=Pr@Fc; sb=sv(M); sym=(M+M.T)/2; skew=(M-M.T)/2
    print(f'L{l} cos abs mean {np.abs(cos).mean():.3f} >0.5 {(np.abs(cos)>0.5).sum()}/1536 >0.8 {(np.abs(cos)>0.8).sum()}/1536 Mnorm {np.linalg.norm(M):.3f} Msv {np.round(sb[:5],2)} MPR {pr(sb):.2f} symfrac {np.linalg.norm(sym)/(np.linalg.norm(sym)+np.linalg.norm(skew)+1e-12):.3f}')
print('--- weight norm vs init (init std 0.02, Wo/Proj 0.007071) ---')
for l in range(4):
    for pre in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        A=W[f'{pre}.{l}']
        init_std=0.007071 if pre in ['W_o','W_proj'] else 0.02
        print(f'{pre}.{l} std {A.std():.4f} /init {A.std()/init_std:.2f} norm {np.linalg.norm(A):.1f}')
for pre in ['ln1_w','ln2_w']:
    for l in range(4):
        A=W[f'{pre}.{l}']
        print(f'{pre}.{l} mean {A.mean():.3f} std {A.std():.3f} frac<0.1 {(np.abs(A)<0.1).sum()}/384 frac>1.0 {(A>1.0).sum()}/384')
```

Need wait output.<|close|>argument<|sep|><|open|>argument key="python" type="string"<|sep|>import numpy as np
from scipy.linalg import svd, subspace_angles
d=384; HEADS=6; hd=d//HEADS
def sv(A): return svd(A, compute_uv=False)
def pr(s):
    s=np.asarray(s,dtype=float); s=s[s>0]
    return float((s.sum()**2)/(np.sum(s*s))) if len(s) and np.sum(s*s)>0 else 0.0
def cc_max(A,B):
    try:
        ang=subspace_angles(A.T, B.T)
        return np.cos(ang)
    except Exception as e:
        return np.array([np.nan])
print('--- head B=Q^T K symmetry/rank ---')
for l in range(4):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        B=Q.T@K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        sb=sv(B)
        print(f'L{l}H{j} Bnorm {np.linalg.norm(B):.3f} symfrac {np.linalg.norm(sym)/(np.linalg.norm(sym)+np.linalg.norm(skew)+1e-12):.3f} tr {np.trace(B):.3f} sv {np.round(sb[:4],2)} PR {pr(sb):.2f} QKcc_top {np.round(np.sort(cc_max(Q,K))[-3:][::-1],2)}')
print('--- cross-layer alignment: cur K/Q vs prev O head subspaces (max mean top3 cos) ---')
for l in range(1,4):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Kcur=W[f'W_k.{l}'][s,:]; Qcur=W[f'W_q.{l}'][s,:]
        k_vs_prev=[]; q_vs_prev=[]
        for p in range(HEADS):
            sp=slice(p*hd,(p+1)*hd)
            Oprev=W[f'W_o.{l-1}'][:,sp]  # d x hd
            k_vs_prev.append(cc_max(Kcur, Oprev.T))  # Kcur rows (hd,d) vs Oprev columns (d,hd): use Oprev.T (hd,d) row space? 
            q_vs_prev.append(cc_max(Qcur, Oprev.T))
        k_vs_prev=np.array(k_vs_prev); q_vs_prev=np.array(q_vs_prev)
        print(f'L{l}H{j} KvsPrevO top3 {np.round(np.sort(k_vs_prev.ravel())[-3:][::-1],2)} meanmax {k_vs_prev.max(1).mean():.3f} QvsPrevO top3 {np.round(np.sort(q_vs_prev.ravel())[-3:][::-1],2)} meanmax {q_vs_prev.max(1).mean():.3f}')
print('--- MLP hidden input vector Fc[m] vs output vector W_proj[:,m] cosine ---')
for l in range(4):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    num=np.sum(Fc*Pr.T,axis=1)  # Pr.T (hidden,d), Fc (hidden,d)
    den=np.linalg.norm(Fc,axis=1)*np.linalg.norm(Pr,axis=0)+1e-12
    cos=num/den
    M=Pr@Fc; sb=sv(M); sym=(M+M.T)/2; skew=(M-M.T)/2
    print(f'L{l} cos abs mean {np.abs(cos).mean():.3f} >0.5 {(np.abs(cos)>0.5).sum()}/1536 >0.8 {(np.abs(cos)>0.8).sum()}/1536 Mnorm {np.linalg.norm(M):.3f} Msv {np.round(sb[:5],2)} MPR {pr(sb):.2f} symfrac {np.linalg.norm(sym)/(np.linalg.norm(sym)+np.linalg.norm(skew)+1e-12):.3f}')
print('--- weight norm vs init (init std 0.02, Wo/Proj 0.007071) ---')
for l in range(4):
    for pre in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        A=W[f'{pre}.{l}']
        init_std=0.007071 if pre in ['W_o','W_proj'] else 0.02
        print(f'{pre}.{l} std {A.std():.4f} /init {A.std()/init_std:.2f} norm {np.linalg.norm(A):.1f}')
for pre in ['ln1_w','ln2_w']:
    for l in range(4):
        A=W[f'{pre}.{l}']
        print(f'{pre}.{l} mean {A.mean():.3f} std {A.std():.3f} frac<0.1 {(np.abs(A)<0.1).sum()}/384 frac>1.0 {(A>1.0).sum()}/384')<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>