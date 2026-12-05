```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=d//HEADS
print('MLP layer: fc_rank90 fc_svtop/sum fc_svsum | proj_rank90 proj_svtop/sum proj_svsum | align_mean fcrownorm projcolnorm | MP trace norm MPdiagdom MP_sympos MP_symneg MP_eigmax absmax')
for l in range(LAYERS):
    Fc=W[f'W_fc.{l}']      # (1536,384): hidden x in
    P=W[f'W_proj.{l}']     # (384,1536): out x hidden
    svf=np.linalg.svd(Fc, compute_uv=False); svp=np.linalg.svd(P, compute_uv=False)
    def r90(sv):
        s=np.cumsum(sv)/sv.sum(); return int(np.searchsorted(s,0.9)+1), float(sv[0]/sv.sum()), float(sv.sum())
    rf,rtopf,rsumf=r90(svf); rp,topp,psum=r90(svp)
    # alignment between hidden neuron m input weights Fc[m,:] and output weights P[:,m]
    a=Fc                      # (1536,384) row m = input weights of hidden m
    b=P.T                     # (1536,384) row m = output weights of hidden m
    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    align=np.where(denom>1e-12,(a*b).sum(axis=1)/np.where(denom>1e-12,denom,1),0)
    MP=P @ Fc                 # (384,384) linear in->out map (pre-relu)
    MPn=float(np.linalg.norm(MP)); MPtr=float(np.trace(MP))
    ad=np.abs(np.diag(MP)); ao=np.abs(MP)-np.diag(ad)
    MPdiagdom=float(ad.sum()/(ao.sum()+1e-12))
    sym=(MP+MP.T)/2; eig=np.linalg.eigvalsh(sym)
    pos=float(eig[eig>0].sum()); neg=float(eig[eig<0].sum())
    top5=np.sort(np.abs(eig))[-5:][::-1]
    print(f'L{l} fc_r90 {rf} {rtopf:.3f} {rsumf:.3f} | proj_r90 {rp} {topp:.3f} {psum:.3f} | align {float(align.mean()):.3f} {float(np.linalg.norm(Fc,axis=1).mean()):.3f} {float(np.linalg.norm(P,axis=0).mean()):.3f} | MP {MPtr:.3f} {MPn:.3f} {MPdiagdom:.3f} {pos:.3f} {neg:.3f} {np.array2string(top5,precision=2,separator=",")} {float(eig.max()):.3f} {float(np.abs(eig).max()):.3f}')
print('init ref: Wq/Wk/Wv/Wo entry sd 0.02 -> 64x384 norm ~3.14; W_fc/W_proj entry sd 0.007071 -> norm ~5.43')
```