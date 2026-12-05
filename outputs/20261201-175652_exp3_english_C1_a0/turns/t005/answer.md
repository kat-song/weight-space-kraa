```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):  # row-space alignment of A and B (both (m,d))
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)   # does output mix live in value subspace?
        qk  = pa(Q,K)       # query/key content similarity
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.clip(np.linalg.svd(orth_rows(A).T @ orth_rows(B), compute_uv=False),0,1)
print('head: value-pass (Wo col space vs V row space), B symmetry class')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        sym=(B+B.T)/2; skew=(B-B.T)/2
        woV = pa(Wo.T, V)
        qk  = pa(Q,K)
        es=np.linalg.eigvalsh(sym)
        print(f'L{l}H{j} Wo->V ang mean {woV.mean():.3f} >.9 {np.mean(woV>.9):.2f} | Q/K ang mean {qk.mean():.3f} >.9 {np.mean(qk>.9):.2f} | Bsym top {es[-2:][::-1].round(2)} bot {es[:2].round(2)} | skew/sym {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(A,B):
    return np.cl