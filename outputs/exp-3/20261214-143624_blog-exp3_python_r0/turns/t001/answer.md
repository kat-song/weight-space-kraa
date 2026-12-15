I'll start by running diagnostics on the weight matrices to look for structure: attention head usage scales, QK alignment/symmetry (content matching vs positional), value pass-through, and MLP statistics — all compared against initialization scales.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=140, threshold=20000)
HEADS, LAYERS, d = 6, 4, 384
hd = d // HEADS
print(f"init ref: F(q/k slice) ~ {0.02*np.sqrt(384*hd):.2f}, F(Wo slice) ~ {0.007071*np.sqrt(384*hd):.2f}, op(init slice) ~ {0.02*(np.sqrt(384)+np.sqrt(hd)):.2f}")
print(f"init ref MLP: F(Wfc) ~ {0.02*np.sqrt(1536*384):.1f}, F(Wpr) ~ {0.007071*np.sqrt(384*1536):.1f}")
for l in range(LAYERS):
    print(f"\n===== LAYER {l} =====")
    for name in [f'ln1_w.{l}', f'ln2_w.{l}']:
        a = W[name]
        print(f"  {name}: mean={a.mean():.4f} std={a.std():.4f} min={a.min():.4f} max={a.max():.4f}")
    for j in range(HEADS):
        s = slice(j*hd, (j+1)*hd)
        Wq = W[f'W_q.{l}'][:, s].astype(np.float64)
        Wk = W[f'W_k.{l}'][:, s].astype(np.float64)
        Wv = W[f'W_v.{l}'][:, s].astype(np.float64)
        Wo = W[f'W_o.{l}'][:, s].astype(np.float64)
        def svd(A): return np.linalg.svd(A, compute_uv=False)
        sq, sk, svd_v, so = svd(Wq), svd(Wk), svd(Wv), svd(Wo)
        Fq, Fk, Fv, Fo = map(np.linalg.norm, (Wq, Wk, Wv, Wo))
        M = Wq.T @ Wk
        sm = svd(M)
        Qr, _ = np.linalg.qr(Wq); Kr, _ = np.linalg.qr(Wk)
        pa = svd(Qr.T @ Kr)[0]
        Vr, _ = np.linalg.qr(Wv); Or, _ = np.linalg.qr(Wo)
        pv = svd(Vr.T @ Or)[0]
        P = Wo.T @ Wv
        sp = svd(P)
        asym = np.linalg.norm(M - M.T) / (np.linalg.norm(M) + 1e-12)
        print(f"H{j}: Fq={Fq:6.2f} Fk={Fk:6.2f} Fv={Fv:6.2f} Fo={Fo:6.2f} Fo/Fv={Fo/Fv:5.2f} |M|={np.linalg.norm(M):7.2f} topM={sm[0]:7.2f} sumM={sm.sum():9.2f} trM={np.trace(M):9.2f} asym={asym:.3f} pa_mean={pa.mean():.3f} pa_max={pa.max():.3f} pv_mean={pv.mean():.3f} |P|op={sp[0]:7.2f} trP={np.trace(P):9.2f} rM50={int(np.sum(sm>sm[0]*0.5))} rq50={int(np.sum(sq>sq[0]*0.5))} rk50={int(np.sum(sk>sk[0]*0.5))}")
    Wfc = W[f'W_fc.{l}'].astype(np.float64); Wpr = W[f'W_proj.{l}'].astype(np.float64)
    sfc = svd(Wfc); spr = svd(Wpr)
    rn = np.linalg.norm(Wfc, axis=1); cn = np.linalg.norm(Wpr, axis=0)
    align = np.diag((Wfc/rn[:,None]) @ (Wpr/cn[None,:]))
    print(f"MLP: Ffc={np.linalg.norm(Wfc):8.1f} opfc={sfc[0]:7.2f} r50fc={int(np.sum(sfc>sfc[0]*0.5))} rn mean={rn.mean():5.2f} max={rn.max():5.2f} | Fpr={np.linalg.norm(Wpr):8.1f} oppr={spr[0]:7.2f} r50pr={int(np.sum(spr>spr[0]*0.5))} cn mean={cn.mean():5.2f} max={cn.max():5.2f} align mean={align.mean():.3f} max={align.max():.3f} >0.5={int(np.sum(align>0.5))} >0.8={int(np.sum(align>0.8))}")
for name in ['lnf_w','lnf_b']:
    a = W[name]
    print(f"\n{name}: mean={a.mean():.4f} std={a.std():.4f} min={a.min():.4f} max={a.max():.4f}")
```