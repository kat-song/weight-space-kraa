```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def sv(X):
    return np.linalg.svd(X, compute_uv=False)
def participation(s):
    s=np.asarray(s,float); s=s[s>0]
    if len(s)==0: return 0.0
    return float((s.sum()**2)/(s**2).sum())
def top_cos_uv(B):
    U,S,Vt=np.linalg.svd(B, full_matrices=False)
    return float(S[0]), float(S[1]/S[0] if S[0]>0 else 0), float(np.abs(U[:,0] @ Vt[0,:])), participation(S), U[:,0], Vt[0,:]
print('head B=Q.T@K (query input dir u, key input dir v), A=Wo@V')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        s0,sratio,cosuv,pr,u,v = top_cos_uv(B)
        A=Wo @ V
        sA=sv(A)
        # expected random ||A||_F given norms
        expA=np.linalg.norm(Q)*0 + np.linalg.norm(Wo)*np.linalg.norm(V)/np.sqrt(hd)
        print(f'L{l}H{j} B: s0 {s0:.3f} s1/s0 {sratio:.3f} cos(u,v) {cosuv:.3f} pr {pr:.2f} | A: norm {np.linalg.norm(A):.3f} exp {expA:.3f} ratio {np.linalg.norm(A)/expA:.3f} sA0 {sA[0]:.3f} sA1 {sA[1]:.3f} prA {participation(sA):.2f} | QKsv {np.round(sv(Q@K.T)[:3],3)}')
# LayerNorm weight stats concise
print('\nLN stats')
for l in range(LAYERS):
    for base in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{base}.{l}']
        print(f'L{l} {base:6s} mean {a.mean(): .3f} std {a.std(): .3f} min {a.min(): .3f} max {a.max(): .3f} frac>1 {np.mean(a>1):.2f} frac<0.5 {np.mean(a<0.5):.2f}')
# effective ranks of matrices
print('\neffective rank participation')
for l in range(LAYERS):
    for base in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        a=W[f'{base}.{l}']
        s=sv(a)
        print(f'L{l} {base:6s} pr {participation(s):.1f} s0 {s[0]:.3f} s1 {s[1]:.3f} s2 {s[2]:.3f} s0/sum {s[0]/s.sum():.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS

def sv(X):
    return np.linalg.svd(X, compute_uv=False)
def participation(s):
    s=np.asarray(s,float); s=s[s>0]
    if len(s)==0: return 0.0
    return float((s.sum()**2)/(s**2).sum())
def top_cos_uv(B):
    U,S,Vt=np.linalg.svd(B, full_matrices=False)
    return float(S[0]), float(S[1]/S[0] if S[0]>0 else 0), float(np.abs(U[:,0] @ Vt[0,:])), participation(S), U[:,0], Vt[0,:]
print('head B=Q.T@K (query input dir u, key input dir v), A=Wo@V')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        s0,sratio,cosuv,pr,u,v = top_cos_uv(B)
        A=Wo @ V
        sA=sv(A)
        expA=np.linalg.norm(Wo)*np.linalg.norm(V)/np.sqrt(hd)
        print(f'L{l}H{j} B: s0 {s0:.3f} s1/s0 {sratio:.3f} cos(u,v) {cosuv:.3f} pr {pr:.2f} | A: norm {np.linalg.norm(A):.3f} exp {expA:.3f} ratio {np.linalg.norm(A)/expA:.3f} sA0 {sA[0]:.3f} sA1 {sA[1]:.3f} prA {participation(sA):.2f} | QKsv {np.round(sv(Q@K.T)[:3],3)}')
print('\nLN stats')
for l in range(LAYERS):
    for base in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{base}.{l}']
        print(f'L{l} {base:6s} mean {a.mean(): .3f} std {a.std(): .3f} min {a.min(): .3f} max {a.max(): .3f} frac>1 {np.mean(a>1):.2f} frac<0.5 {np.mean(a<0.5):.2f}')
print('\neffective rank participation')
for l in range(LAYERS):
    for base in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        a=W[f'{base}.{l}']
        s=sv(a)
        print(f'L{l} {base:6s} pr {participation(s):.1f} s0 {s[0]:.3f} s1 {s[1]:.3f} s2 {s[2]:.3f} s0/sum {s[0]/s.sum():.3f}')
```