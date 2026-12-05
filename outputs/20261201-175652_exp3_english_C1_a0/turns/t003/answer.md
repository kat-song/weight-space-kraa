```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    # orthonormal basis for row space of A (hd x d), returns d x hd
    Q,_=np.linalg.qr(A.T)  # d x hd
    return Q
def principal_angles(Q,K):
    Qr=orth_rows(Q); Kr=orth_rows(K)
    M=Qr.T @ Kr
    s=np.linalg.svd(M, compute_uv=False)
    s=np.clip(s,0,1)
    return s  # cosines of principal angles, 1=aligned
def participation(s):
    s=np.asarray(s,float); s=s[s>0]
    return float((s.sum()**2)/(s**2).sum()) if len(s) else 0.0
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        ang=principal_angles(Q,K)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
# Compare Q/K subspaces across heads within/between layers: average principal angle cos between row spaces
print('\ncross-head row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    row=[]
    for k in range(len(heads)):
        M=heads[i][1].T @ heads[k][1]
        row.append(float(np.linalg.svd(M, compute_uv=False).mean()))
    print(heads[i][0], np.round(row,3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
def participation(s):
    s=np.asarray(s,float); s=s[s>0]
    return float((s.sum()**2)/(s**2).sum()) if len(s) else 0.0
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/||Q|| if False else np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {ang.mean():.3f} med {np.median(ang):.3f} >.9 {np.mean(ang>.9):.2f} >.7 {np.mean(ang>.7):.2f} <.3 {np.mean(ang<.3):.2f} | B sym {sym:.3f} skew {skew:.3f} skewratio {skew/(sym+1e-12):.3f} ||Q-K||/||Q|| {np.linalg.norm(Q-K)/np.linalg.norm(Q):.3f} ||Q+K||/||Q|| {np.linalg.norm(Q+K)/np.linalg.norm(Q):.3f} | QKsv {np.round(np.linalg.svd(Q@K.T, compute_uv=False)[:3],3)}')
print('\ncross-head Q row space alignment (mean cos principal angles):')
heads=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        heads.append((f'L{l}H{j}', orth_rows(W[f'W_q.{l}'][s,:])))
for i in range(len(heads)):
    print(heads[i][0], np.round([float(np.linalg.svd(heads[i][1].T @ heads[k][1], compute_uv=False).mean()) for k in range(len(heads))],3))
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def orth_rows(A):
    Q,_=np.linalg.qr(A.T)
    return Q
print('head Q/K subspace alignment and B symmetry')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        Qr=orth_rows(Q); Kr=orth_rows(K)
        ang=np.clip(np.linalg.svd(Qr.T @ Kr, compute_uv=False),0,1)
        sym=np.linalg.norm(B+B.T); skew=np.linalg.norm(B-B.T)
        print(f'L{l}H{j} angcos mean {