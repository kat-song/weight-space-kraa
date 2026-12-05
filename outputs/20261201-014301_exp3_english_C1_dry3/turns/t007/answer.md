```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=d//HEADS
print('head l j: Cnorm Ctrace Csympos Csymneg Cskewnorm diagdom alphaI_err | C_eigmax absmax top5sym | qk_svd_ratio top/sum')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]
        C=Wq.T @ Wk
        Cn=float(np.linalg.norm(C)); Ctr=float(np.trace(C))
        sym=(C+C.T)/2; skew=(C-C.T)/2
        eig=np.linalg.eigvalsh(sym)
        pos=float(eig[eig>0].sum()); neg=float(eig[eig<0].sum())
        skewn=float(np.linalg.norm(skew))
        ad=np.abs(np.diag(C)); ao=np.abs(C)-np.diag(ad)  # includes diag? np.diag(ad) matrix diag; abs(C)-diag(ad) zeroes diag
        diagdom=float(ad.sum()/(ao.sum()+1e-12))
        # optimal alpha for C ~ alpha I (least squares on all entries)
        alpha=float(np.trace(C)/d) if d else 0
        err=float(np.linalg.norm(C-alpha*np.eye(d))/Cn) if Cn>0 else 0
        sv=np.linalg.svd(C, compute_uv=False)
        ratio=float(sv[0]/sv.sum()) if len(sv) else 0
        top5=np.sort(np.abs(eig))[-5:][::-1]
        print(f'L{l}H{j} {Cn:.3f} {Ctr:.3f} {pos:.3f} {neg:.3f} {skewn:.3f} {diagdom:.3f} {alpha:.3f} {err:.3f} | {float(eig.max()):.3f} {float(np.abs(eig).max()):.3f} {np.array2string(top5,precision=2,separator=",")} {ratio:.3f}')
print('MLP layer: fc_rank90 fc_svtop/sum proj_rank90 proj_svtop/sum | rowcol_align_mean fc_row_norm proj_col_norm | fc_proj_trace norm')
for l in range(LAYERS):
    Fc=W[f'W_fc.{l}']; P=W[f'W_proj.{l}'] # (384,1536)
    svf=np.linalg.svd(Fc, compute_uv=False); svp=np.linalg.svd(P, compute_uv=False)
    def rank90(sv):
        s=np.cumsum(sv)/sv.sum(); return int(np.searchsorted(s,0.9)+1), float(sv[0]/sv.sum()), float(sv.sum())
    rf,rtopf,rsumf=rank90(svf); rp,topp,psum=rank90(svp)
    # align each fc row (in->hidden) with corresponding proj column (hidden->out) for same hidden neuron: cosine between Fc[:,m] and P[:,m]? P shape (d,1536), column m = P[:,m]
    Fc_rows=Fc.T # (1536,384) each hidden neuron input weights
    P_cols=P # (384,1536) each hidden neuron output weights column
    # cosine between Fc_rows[m] and P_cols[:,m]
    a=Fc_rows; b=P_cols.T # (1536,384)
    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    align=np.where(denom>1e-12,(a*b).sum(axis=1)/np.where(denom>1e-12,denom,1),0)
    # trace of P @ Fc? output map for linear no relu: P (d,1536) @ Fc (1536,d) = d x d
    MP=P @ Fc
    print(f'L{l} fc_r90 {rf} {rtopf:.3f} {rsumf:.3f} | proj_r90 {rp} {topp:.3f} {psum:.3f} | align {float(align.mean()):.3f} {float(np.linalg.norm(Fc,axis=1).mean()):.3f} {float(np.linalg.norm(P,axis=0).mean()):.3f} | MP {float(np.trace(MP)):.3f} {float(np.linalg.norm(MP)):.3f}')
```