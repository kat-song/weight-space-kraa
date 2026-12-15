The output layer keys don't exist (they're withheld), but I have all four transformer blocks. Now let me probe head structure more: Q vs K alignment, symmetric vs antisymmetric parts of the content matrix M = WqᵀWk (which reveals content-matching vs order/opposite-content behavior), rank details, and the L0 MLP's low-rank structure.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=150, threshold=20000)
HEADS, LAYERS, d = 6, 4, 384
hd = d // HEADS
print("=== head-level QK geometry ===")
for l in range(LAYERS):
    for j in range(HEADS):
        s = slice(j*hd, (j+1)*hd)
        Wq = W[f'W_q.{l}'][:, s].astype(np.float64)
        Wk = W[f'W_k.{l}'][:, s].astype(np.float64)
        Wv = W[f'W_v.{l}'][:, s].astype(np.float64)
        Wo = W[f'W_o.{l}'][:, s].astype(np.float64)
        M = Wq.T @ Wk
        S = (M + M.T) / 2; A = (M - M.T) / 2
        eS = np.linalg.eigvalsh(S)
        sv = np.linalg.svd(M, compute_uv=False)
        dQK = np.linalg.norm(Wq - Wk) / (np.linalg.norm(Wq) + np.linalg.norm(Wk))
        colWq = np.linalg.norm(Wq, axis=0); colWk = np.linalg.norm(Wk, axis=0); colWo = np.linalg.norm(Wo, axis=0)
        print(f"L{l}H{j}: dQK={dQK:.3f} ||S||={np.linalg.norm(S):7.2f} ||A||={np.linalg.norm(A):7.2f} "
              f"eS(top)={np.round(eS[-3:][::-1],2)} eS(bot)={np.round(eS[:3],2)} "
              f"svM(top4)={np.round(sv[:4],2)} trM={np.trace(M):8.2f} "
              f"|colWq|mn={colWq.mean():.2f} |colWk|mn={colWk.mean():.2f} |colWo|mn={colWo.mean():.2f} |colWo|mx={colWo.max():.2f}")
print("=== MLP structure ===")
for l in range(LAYERS):
    Wfc = W[f'W_fc.{l}'].astype(np.float64); Wpr = W[f'W_proj.{l}'].astype(np.float64)
    rn = np.linalg.norm(Wfc, axis=1); cn = np.linalg.norm(Wpr, axis=0)
    sfc = np.linalg.svd(Wfc, compute_uv=False); spr = np.linalg.svd(Wpr, compute_uv=False)
    print(f"L{l}: Wfc row norms top8={np.round(np.sort(rn)[-8:][::-1],2)}")
    print(f"L{l}: Wpr col norms top8={np.round(np.sort(cn)[-8:][::-1],2)}")
    print(f"L{l}: sfc={np.round(sfc[:8],2)} ... sfc tail={np.round(sfc[-4:],2)} | spr top8={np.round(spr[:8],2)}")
    # alignment of top fc rows with top pr columns
    R = Wfc / np.maximum(rn[:, None], 1e-12)
    C = Wpr / np.maximum(cn[None, :], 1e-12)
    al = np.diag(R @ C.T)
    print(f"L{l}: diag align sorted={np.round(np.sort(np.abs(al))[-8:],2)}")
```