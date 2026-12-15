The run confirmed substantial training signal (weights far above init scales) but my MLP alignment code had a dimension bug. Let me fix that and run a deeper circuit analysis: Q-vs-K subspace alignment, value-pass-through (Wv vs Wq/Wk), and crucially whether Layer-0 outputs feed into Layer-1 queries (the classic previous→induction circuit).

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160, threshold=20000)
HEADS, LAYERS, d = 6, 4, 384
hd = d // HEADS

def sub(A):  # orthonormal basis of column space
    Q, _ = np.linalg.qr(np.array(A, dtype=np.float64))
    return Q

def princ(A, B):  # mean cosine of principal angles between col spaces
    return np.mean(np.linalg.svd(sub(A).T @ sub(B), compute_uv=False))

print("=== per-head: dQK, trM sign, ||Wv-Wk||, ||Wv-Wq||, Wo col-norm stats ===")
for l in range(LAYERS):
    for j in range(HEADS):
        s = slice(j*hd, (j+1)*hd)
        Wq = W[f'W_q.{l}'][:, s].astype(np.float64); Wk = W[f'W_k.{l}'][:, s].astype(np.float64)
        Wv = W[f'W_v.{l}'][:, s].astype(np.float64); Wo = W[f'W_o.{l}'][:, s].astype(np.float64)
        dqk = np.linalg.norm(Wq-Wk)/(np.linalg.norm(Wq)+np.linalg.norm(Wk))
        dvk = np.linalg.norm(Wv-Wk)/(np.linalg.norm(Wv)+np.linalg.norm(Wk))
        dvq = np.linalg.norm(Wv-Wq)/(np.linalg.norm(Wv)+np.linalg.norm(Wq))
        M = Wq.T @ Wk
        cn = np.linalg.norm(Wo, axis=0)
        print(f"L{l}H{j}: dQK={dqk:.3f} dVK={dvk:.3f} dVQ={dvq:.3f} trM={np.trace(M):8.2f} ||M||={np.linalg.norm(M):7.2f} "
              f"Wo_coln mean={cn.mean():.2f} max={cn.max():.2f} min={cn.min():.2f}")

print("\n=== L0 Wo column-space -> L1 Wq/Wk row-space alignment (circuit: L0 output feeds L1 input) ===")
# row space of Wq[:,s] = column space of Wq[:,s].T
for j0 in range(HEADS):
    s0 = slice(j0*hd, (j0+1)*hd)
    Wo0 = sub(W[f'W_o.0'][:, s0].T)  # output directions written by L0 head j0 (in residual space)
    row = []
    for j1 in range(HEADS):
        s1 = slice(j1*hd, (j1+1)*hd)
        Wq1 = sub(W[f'W_q.1'][:, s1].T)  # residual dirs read by L1 head j1 query
        Wk1 = sub(W[f'W_k.1'][:, s1].T)
        Wv1 = sub(W[f'W_v.1'][:, s1].T)
        row.append(f"q{princ(Wo0, Wq1):.2f} k{princ(Wo0, Wk1):.2f} v{princ(Wo0, Wv1):.2f}")
    print(f"L0H{j0}->L1: " + "  ".join(row))

print("\n=== within-layer head redundancy: mean principal angle between Wq subspaces ===")
for l in range(LAYERS):
    Qs = [sub(W[f'W_q.{l}'][:, slice(j*hd,(j+1)*hd)].T) for j in range(HEADS)]
    print(f"L{l} Wq subspace pairwise mean cos: ", np.round(np.mean([[princ(Qs[i],Qs[j]) for j in range(HEADS)] for i in range(HEADS)]), 3))

print("\n=== MLP: fixed alignment + spectra ===")
for l in range(LAYERS):
    Wfc = W[f'W_fc.{l}'].astype(np.float64); Wpr = W[f'W_proj.{l}'].astype(np.float64)
    rn = np.linalg.norm(Wfc, axis=1); cn = np.linalg.norm(Wpr, axis=0)
    R = Wfc / np.maximum(rn[:, None], 1e-12); C = Wpr / np.maximum(cn[None, :], 1e-12)
    al = np.diag(R @ C)  # hidden unit i: read-dir vs write-dir alignment
    sfc = np.linalg.svd(Wfc, compute_uv=False); spr = np.linalg.svd(Wpr, compute_uv=False)
    print(f"L{l}: align diag: mean={al.mean():.3f} >0.5={int(np.sum(al>0.5))} >0.8={int(np.sum(al>0.8))} max={al.max():.3f}")
    print(f"L{l}: sfc={np.round(sfc[:6],2)} ... tail={np.round(sfc[-3:],2)} | spr={np.round(spr[:6],2)} ... tail={np.round(spr[-3:],2)}")
    print(f"L{l}: Wfc rownorm mean={rn.mean():.2f} max={rn.max():.2f} | Wpr colnorm mean={cn.mean():.2f} max={cn.max():.2f}")

print("\n=== LN weight percentiles ===")
for l in range(LAYERS):
    for pre in ['ln1', 'ln2']:
        a = W[f'{pre}_w.{l}']
        print(f"{pre}_w.{l}: pct10={np.percentile(a,10):.3f} pct50={np.percentile(a,50):.3f} pct90={np.percentile(a,90):.3f} min={a.min():.3f} frac<0.2={np.mean(a<0.2):.3f}")
```