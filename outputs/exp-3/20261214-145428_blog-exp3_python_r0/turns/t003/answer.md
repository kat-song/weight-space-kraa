```python
import numpy as np
from scipy.linalg import svd, svdvals, orth

def qr_basis(A):
    Q,R=np.linalg.qr(A)
    diag=np.abs(np.diag(R))
    tol=1e-9*max(1.0, float(diag.max()) if diag.size else 1.0)
    return Q[:, diag>tol]

def procrustes_err(A,B): # A,B d x r, compare column subspaces up to orthogonal transform
    A=qr_basis(A); B=qr_basis(B)
    r=min(A.shape[1], B.shape[1])
    if r==0: return 0.0
    M=A[:,:r].T @ B[:,:r]
    U,S,Vt=svd(M)
    return float(np.sqrt(max(0.0, 2*r - 2*float(S.sum()))))

def canon(A,B):
    A=qr_basis(A); B=qr_basis(B)
    if A.shape[1]==0 or B.shape[1]==0: return np.array([0.0])
    C=A.T @ B
    s=svdvals(C)
    return np.clip(s,0,1)

print('init stds: attention/MLP except Wo/Wproj=0.02; Wo/Wproj=0.007071')
print('L H | cc_qk mean/top3 | proc_err_qk | qk_symratio | rv(row norm V) vs co(col norm O) corr | normV row mean/max | normO col mean/max | trained_signal_std q k v o proj')
for l in range(4):
    hd=64
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][:,s]; K=W[f'W_k.{l}'][:,s]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        c=canon(Q,K)
        top3=np.round(c[:3],3) if c.size>=3 else np.round(c,3)
        pe=procrustes_err(Q,K)
        M=Q@K.T; S=(M+M.T)/2; A=(M-M.T)/2
        sr=float(np.linalg.norm(A)/max(np.linalg.norm(S),1e-12))
        rnv=np.linalg.norm(V,axis=1); rco=np.linalg.norm(O,axis=0)
        corr=float(np.corrcoef(rnv,rco)[0,1]) if rnv.std()>1e-12 and rco.std()>1e-12 else 0.0
        sig={}
        for pre,A0 in [('W_q',Q),('W_k',K),('W_v',V),('W_o',O)]:
            init=0.007071 if pre=='W_o' else 0.02
            sig[pre]=round(float(np.sqrt(max(0.0,A0.std()**2-init**2))),4)
        init=0.007071
        sig['W_proj']=round(float(np.sqrt(max(0.0,W[f'W_proj.{l}'].std()**2-init**2))),4)
        print(f'{l} {j} | {float(c.mean()):.3f} {top3} | {pe:.3f} | {sr:.3f} | {corr:.3f} | {float(rnv.mean()):.3f}/{float(rnv.max()):.3f} {float(rco.mean()):.3f}/{float(rco.max()):.3f} | {sig}')
    print()
# kurtosis of trained matrices (excess) after standardizing by trained std
print('excess kurtosis of trained matrices:')
for l in range(4):
    row=[]
    for pre in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        A=W[f'{pre}.{l}']; A=(A-A.mean())/A.std()
        k=float((A**4).mean()-3)
        row.append(f'{pre}:{k:.2f}')
    print('layer',l,'; '.join(row))
```

Need wait output. But maybe enough. Let's send.```python
import numpy as np
from scipy.linalg import svd, svdvals

def qr_basis(A):
    Q,R=np.linalg.qr(A)
    diag=np.abs(np.diag(R))
    tol=1e-9*max(1.0, float(diag.max()) if diag.size else 1.0)
    return Q[:, diag>tol]

def procrustes_err(A,B):
    A=qr_basis(A); B=qr_basis(B)
    r=min(A.shape[1], B.shape[1])
    if r==0: return 0.0
    M=A[:,:r].T @ B[:,:r]
    U,S,Vt=svd(M)
    return float(np.sqrt(max(0.0, 2*r - 2*float(S.sum()))))

def canon(A,B):
    A=qr_basis(A); B=qr_basis(B)
    if A.shape[1]==0 or B.shape[1]==0: return np.array([0.0])
    C=A.T @ B
    s=svdvals(C)
    return np.clip(s,0,1)

print('init stds: attention/MLP except Wo/Wproj=0.02; Wo/Wproj=0.007071')
print('L H | cc_qk mean/top3 | proc_err_qk | qk_symratio | rv(row norm V) vs co(col norm O) corr | normV row mean/max | normO col mean/max | trained_signal_std q k v o proj')
for l in range(4):
    hd=64
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][:,s]; K=W[f'W_k.{l}'][:,s]; V=W[f'W_v.{l}'][s,:]; O=W[f'W_o.{l}'][:,s]
        c=canon(Q,K)
        top3=np.round(c[:3],3) if c.size>=3 else np.round(c,3)
        pe=procrustes_err(Q,K)
        M=Q@K.T; S=(M+M.T)/2; A=(M-M.T)/2
        sr=float(np.linalg.norm(A)/max(np.linalg.norm(S),1e-12))
        rnv=np.linalg.norm(V,axis=1); rco=np.linalg.norm(O,axis=0)
        corr=float(np.corrcoef(rnv,rco)[0,1]) if rnv.std()>1e-12 and rco.std()>1e-12 else 0.0
        sig={}
        for pre,A0 in [('W_q',Q),('W_k',K),('W_v',V),('W_o',O)]:
            init=0.007071 if pre=='W_o' else 0.02
            sig[pre]=round(float(np.sqrt(max(0.0,A0.std()**2-init**2))),4)
        init=0.007071
        sig['W_proj']=round(float(np.sqrt(max(0.0,W[f'W_proj.{l}'].std()**2-init**2))),4)
        print(f'{l} {j} | {float(c.mean()):.3f} {top3} | {pe:.3f} | {sr:.3f} | {corr:.3f} | {float(rnv.mean()):.3f}/{float(rnv.max()):.3f} {float(rco.mean()):.3f}/{float(rco.max()):.3f} | {sig}')
    print()
print('excess kurtosis of trained matrices:')
for l in range(4):
    row=[]
    for pre in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        A=W[f'{pre}.{l}']; A=(A-A.mean())/A.std()
        k=float((A**4).mean()-3)
        row.append(f'{pre}:{k:.2f}')
    print('layer',l,'; '.join(row))
```