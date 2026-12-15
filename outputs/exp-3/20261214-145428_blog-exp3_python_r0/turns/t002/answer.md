```python
import numpy as np
from scipy.linalg import svd, svdvals

def orth_cols(A):
    Q, R = np.linalg.qr(A)
    # drop zero columns if any
    diag = np.abs(np.diag(R))
    keep = diag > 1e-9 * max(1.0, np.abs(np.diag(R)).max() if np.abs(np.diag(R)).size else 1.0)
    return Q[:, keep]

print('head metrics: q=query weight cols, k=key cols, v=value rows, o=output cols')
print('L H | can_corr mean/max | skew/sym | M_effrank | ang_v_o mean/max maxcos>0.9 frac | qknorm_prod | o_col_norm')
for l in range(4):
    hd = 384 // 6
    for j in range(6):
        s = slice(j*hd, (j+1)*hd)
        Q = W[f'W_q.{l}'][:, s]   # d x hd
        K = W[f'W_k.{l}'][:, s]
        V = W[f'W_v.{l}'][s, :]   # hd x d
        Wo = W[f'W_o.{l}'][:, s]  # d x hd
        Qo = orth_cols(Q); Ko = orth_cols(K)
        C = Qo.T @ Ko
        cc = svdvals(C)
        cc = np.clip(cc, 0, 1)
        M = Q @ K.T
        S = (M + M.T)/2
        A = (M - M.T)/2
        ns, nk = np.linalg.norm(S), np.linalg.norm(A)
        sm = svd(M, compute_uv=False)
        eff = float((sm.sum()**2)/(sm**2).sum())
        # principal angles between value row space (V.T d x hd) and output col space Wo d x hd
        Vo = orth_cols(V.T)  # d x r
        Oo = orth_cols(Wo)   # d x r2
        if Vo.shape[1]==0 or Oo.shape[1]==0:
            ang_mean=ang_max=frac=0.0
        else:
            C2 = Vo.T @ Oo
            c2 = svdvals(C2)
            c2 = np.clip(c2, 0, 1)
            ang = np.arccos(c2)
            ang_mean=float(ang.mean()); ang_max=float(ang.max()); frac=float((c2>0.9).mean())
        qknorm = float(np.linalg.norm(Q)*np.linalg.norm(K))
        o_col_norm = float(np.linalg.norm(Wo))
        print(f'{l} {j} | {float(cc.mean()):.3f}/{float(cc.max()):.3f} | {nk/max(ns,1e-12):.3f} | {eff:.1f} | {ang_mean:.3f}/{ang_max:.3f} {frac:.2f} | {qknorm:.3f} | {o_col_norm:.3f}')
    print()
# Layer aggregates of matrix norms relative to param counts and init scales
print('layer matrix norms (Frobenius) and stds:')
for l in range(4):
    print('layer', l, {pre: float(np.linalg.norm(W[f'{pre}.{l}'])) for pre in ['W_q','W_k','W_v','W_o','W_fc','W_proj']},
          {pre: float(W[f'{pre}.{l}'].std()) for pre in ['W_q','W_k','W_v','W_o','W_fc','W_proj']})
print('ln1_w means', [float(W[f'ln1_w.{l}'].mean()) for l in range(4)], 'stds', [float(W[f'ln1_w.{l}'].std()) for l in range(4)])
print('ln2_w means', [float(W[f'ln2_w.{l}'].mean()) for l in range(4)], 'stds', [float(W[f'ln2_w.{l}'].std()) for l in range(4)])
```

Wait output. Need continue after output. But we don't have it yet. Let's send.```python
import numpy as np
from scipy.linalg import svd, svdvals

def orth_cols(A):
    Q, R = np.linalg.qr(A)
    diag = np.abs(np.diag(R))
    keep = diag > 1e-9 * max(1.0, float(np.abs(np.diag(R)).max()) if np.abs(np.diag(R)).size else 1.0)
    return Q[:, keep]

print('head metrics: q=query weight cols, k=key cols, v=value rows, o=output cols')
print('L H | can_corr mean/max | skew/sym | M_effrank | ang_v_o mean/max maxcos>0.9 frac | qknorm_prod | o_col_norm')
for l in range(4):
    hd = 384 // 6
    for j in range(6):
        s = slice(j*hd, (j+1)*hd)
        Q = W[f'W_q.{l}'][:, s]   # d x hd
        K = W[f'W_k.{l}'][:, s]
        V = W[f'W_v.{l}'][s, :]   # hd x d
        Wo = W[f'W_o.{l}'][:, s]  # d x hd
        Qo = orth_cols(Q); Ko = orth_cols(K)
        C = Qo.T @ Ko
        cc = svdvals(C)
        cc = np.clip(cc, 0, 1)
        M = Q @ K.T
        S = (M + M.T)/2
        A = (M - M.T)/2
        ns, nk = np.linalg.norm(S), np.linalg.norm(A)
        sm = svd(M, compute_uv=False)
        eff = float((sm.sum()**2)/(sm**2).sum())
        Vo = orth_cols(V.T)  # d x r
        Oo = orth_cols(Wo)   # d x r2
        if Vo.shape[1]==0 or Oo.shape[1]==0:
            ang_mean=ang_max=frac=0.0
        else:
            C2 = Vo.T @ Oo
            c2 = svdvals(C2)
            c2 = np.clip(c2, 0, 1)
            ang = np.arccos(c2)
            ang_mean=float(ang.mean()); ang_max=float(ang.max()); frac=float((c2>0.9).mean())
        qknorm = float(np.linalg.norm(Q)*np.linalg.norm(K))
        o_col_norm = float(np.linalg.norm(Wo))
        print(f'{l} {j} | {float(cc.mean()):.3f}/{float(cc.max()):.3f} | {nk/max(ns,1e-12):.3f} | {eff:.1f} | {ang_mean:.3f}/{ang_max:.3f} {frac:.2f} | {qknorm:.3f} | {o_col_norm:.3f}')
    print()
print('layer matrix norms and stds:')
for l in range(4):
    print('layer', l, {pre: float(np.linalg.norm(W[f'{pre}.{l}'])) for pre in ['W_q','W_k','W_v','W_o','W_fc','W_proj']},
          {pre: round(float(W[f'{pre}.{l}'].std()),4) for pre in ['W_q','W_k','W_v','W_o','W_fc','W_proj']})
print('ln1_w means', [round(float(W[f'ln1_w.{l}'].mean()),4) for l in range(4)], 'stds', [round(float(W[f'ln1_w.{l}'].std()),4) for l in range(4)])
print('ln2_w means', [round(float(W[f'ln2_w.{l}'].mean()),4) for l in range(4)], 'stds', [round(float(W[f'ln2_w.{l}'].std()),4) for l in range(4)])
```