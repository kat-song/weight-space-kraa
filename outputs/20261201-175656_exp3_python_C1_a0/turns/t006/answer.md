```python
import numpy as np
from numpy.linalg import norm

def colnorm_stats(A, name):
    cn=norm(A,axis=0)
    print(f"{name} colnorm mean={cn.mean():.3f} std={cn.std():.3f} min={cn.min():.3f} max={cn.max():.3f} | <0.2={int((cn<0.2).sum())} <0.3={int((cn<0.3).sum())} <0.5={int((cn<0.5).sum())} >2={int((cn>2).sum())}")
    return cn

for l in range(4):
    print(f'\nLAYER {l} column norms (input dims)')
    for n in ['W_q','W_k','W_v','W_fc']:
        colnorm_stats(W[f'{n}.{l}'], f'{n}.{l}')
    print(f'W_o.{l} colnorm (output residual dims) mean={norm(W[f"W_o.{l}"],axis=0).mean():.3f} min={norm(W[f"W_o.{l}"],axis=0).min():.3f} max={norm(W[f"W_o.{l}"],axis=0).max():.3f} <0.1={int((norm(W[f"W_o.{l}"],axis=0)<0.1).sum())} <0.2={int((norm(W[f"W_o.{l}"],axis=0)<0.2).sum())}')
    print(f'W_proj.{l} colnorm (hidden dims) mean={norm(W[f"W_proj.{l}"],axis=0).mean():.3f} min={norm(W[f"W_proj.{l}"],axis=0).min():.3f} max={norm(W[f"W_proj.{l}"],axis=0).max():.3f} <0.1={int((norm(W[f"W_proj.{l}"],axis=0)<0.1).sum())} <0.2={int((norm(W[f"W_proj.{l}"],axis=0)<0.2).sum())}')
# Intersection of low columns across Q/K/V/fc per layer
for l in range(4):
    low=set(np.where(norm(W[f'W_q.{l}'],axis=0)<0.3)[0])
    for n in ['W_k','W_v','W_fc']:
        low &= set(np.where(norm(W[f'{n}.{l}'],axis=0)<0.3)[0])
    print(f'L{l} columns <0.3 in Q,K,V,FC intersection: {len(low)} {sorted(list(low))[:50]}')
# Row norms of W_fc (hidden units) and W_proj rows (output dims)
for l in range(4):
    rn=norm(W[f'W_fc.{l}'],axis=1)
    print(f'L{l} W_fc rownorm (hidden) mean={rn.mean():.3f} std={rn.std():.3f} min={rn.min():.3f} max={rn.max():.3f} <0.5={int((rn<0.5).sum())} <1={int((rn<1).sum())}')
    rn2=norm(W[f'W_proj.{l}'],axis=1)
    print(f'L{l} W_proj rownorm (output) mean={rn2.mean():.3f} std={rn2.std():.3f} min={rn2.min():.3f} max={rn2.max():.3f} <0.5={int((rn2<0.5).sum())} <1={int((rn2<1).sum())}')
```