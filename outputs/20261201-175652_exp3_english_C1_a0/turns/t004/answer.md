```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3f}')
```

Need continue. We'll see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
def orth_rows(A):
    Q,_=np.linalg.qr(A.T); return Q
def pa(Q,K):
    return np.clip(np.linalg.svd(orth_rows(Q).T @ orth_rows(K), compute_uv=False),0,1)
print('head: Wo-col vs V-row alignment, B sym/skew, B_sym top eig signs')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        B=Q.T @ K
        align=pa(Wo,V)  # column space of Wo vs row space of V
        sym=(B+B.T)/2; skew=(B-B.T)/2
        es=np.linalg.eigvalsh(sym)  # ascending
        print(f'L{l}H{j} WoVang mean {align.mean():.3f} >.9 {np.mean(align>.9):.2f} med {np.median(align):.3f} | Bsym top {es[-3:][::-1].round(2)} bot {es[:3].round(2)} posfrac {np.mean(es>0):.3f} | sym {np.linalg.norm(sym):.3f} skew {np.linalg.norm(skew):.3f} ratio {np.linalg.norm(skew)/np.linalg.norm(sym):.3