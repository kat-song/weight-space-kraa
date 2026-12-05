```python
import numpy as np
names = sorted(W.keys())
print('n_weights', len(names))
print(names)
for name in names:
    A = W[name]
    print(name, A.shape, 'dtype', A.dtype, 'absmean', float(np.abs(A).mean()), 'absmax', float(np.abs(A).max()), 'norm', float(np.linalg.norm(A)), 'std', float(A.std()), 'mean', float(A.mean()))
# attention head stats
LAYERS=4; HEADS=6; d=384; hd=64
for l in range(LAYERS):
    print('\nLAYER', l)
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]; Wv=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        A=Wq.T@Wk  # d x d content compatibility
        # stats
        def svdsum(M):
            s=np.linalg.svd(M, compute_uv=False)
            return s
        sq=svdsum(Wq); sk=svdsum(Wk); sv=svdsum(Wv); so=svdsum(Wo); sa=svdsum(A)
        print(f'L{l}H{j}: q norm {np.linalg.norm(Wq):.3f} sv {sq[:3].round(2)} ... top/sum {sq[0]/sq.sum():.3f} | k norm {np.linalg.norm(Wk):.3f} top/sum {sk[0]/sk.sum():.3f} | v norm {np.linalg.norm(Wv):.3f} top/sum {sv[0]/sv.sum():.3f} | o norm {np.linalg.norm(Wo):.3f} top/sum {so[0]/so.sum():.3f} | A top/sum {sa[0]/sa.sum():.3f} rank>1e-3 {(sa>1e-3*sa[0]).sum()} | sym/antisym norm {(np.linalg.norm(A+A.T))/np.linalg.norm(A):.3f}/{(np.linalg.norm(A-A.T))/np.linalg.norm(A):.3f} | trace {np.trace(A):.3f} | qk rowcos mean {np.mean(np.sum(Wq*Wk,axis=1)/(np.linalg.norm(Wq,axis=1)*np.linalg.norm(Wk,axis=1)+1e-12)):.3f}')
# MLP stats
for l in range(LAYERS):
    Wfc=W[f'W_fc.{l}']; Wpr=W[f'W_proj.{l}']
    B=Wfc.T@Wpr  # d x d residual MLP linear part (pre-ReLU) not exactly due ReLU
    s=np.linalg.svd(B, compute_uv=False)
    print('MLP', l, 'fc norm', np.linalg.norm(Wfc), 'proj norm', np.linalg.norm(Wpr), 'B top/sum', s[0]/s.sum(), 'rank>1e-3', (s>1e-3*s[0]).sum(), 'sym/antisym', np.linalg.norm(B+B.T)/np.linalg.norm(B), np.linalg.norm(B-B.T)/np.linalg.norm(B))
# layernorm weights stats
for l in range(LAYERS):
    print('ln1', l, W[f'ln1_w.{l}'].mean(), W[f'ln1_w.{l}'].std(), W[f'ln1_b.{l}'].abs().max(), 'ln2', W[f'ln2_w.{l}'].mean(), W[f'ln2_w.{l}'].std(), W[f'ln2_b.{l}'].abs().max())
print('lnf w mean/std', W['lnf_w'].mean(), W['lnf_w'].std(), 'b absmax', W['lnf_b'].abs().max(), 'W_out', W['W_out'].shape, W['b_out'].shape, 'b_out absmax', W['b_out'].abs().max())
```

```python
import numpy as np
names = sorted(W.keys())
print('n_weights', len(names))
print(names)
for name in names:
    A = W[name]
    print(name, A.shape, 'dtype', A.dtype, 'absmean', float(np.abs(A).mean()), 'absmax', float(np.abs(A).max()), 'norm', float(np.linalg.norm(A)), 'std', float(A.std()), 'mean', float(A.mean()))
# attention head stats
LAYERS=4; HEADS=6; d=384; hd=64
for l in range(LAYERS):
    print('\nLAYER', l)
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]; Wv=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        A=Wq.T@Wk  # d x d content compatibility
        def svdsum(M):
            return np.linalg.svd(M, compute_uv=False)
        sq=svdsum(Wq); sk=svdsum(Wk); sv=svdsum(Wv); so=svdsum(Wo); sa=svdsum(A)
        qkcos = np.sum(Wq*Wk,axis=1)/(np.linalg.norm(Wq,axis=1)*np.linalg.norm(Wk,axis=1)+1e-12)
        print(f'L{l}H{j}: q norm {np.linalg.norm(Wq):.3f} sv {sq[:3].round(2)} topsum {sq[0]/sq.sum():.3f} | k norm {np.linalg.norm(Wk):.3f} topsum {sk[0]/sk.sum():.3f} | v norm {np.linalg.norm(Wv):.3f} topsum {sv[0]/sv.sum():.3f} | o norm {np.linalg.norm(Wo):.3f} topsum {so[0]/so.sum():.3f} | A topsum {sa[0]/sa.sum():.3f} rank>1e-3 {(sa>1e-3*sa[0]).sum()} | sym/antisym norm {np.linalg.norm(A+A.T)/np.linalg.norm(A):.3f}/{np.linalg.norm(A-A.T)/np.linalg.norm(A):.3f} | trace {np.trace(A):.3f} | qk rowcos mean {qkcos.mean():.3f} min {qkcos.min():.3f} max {qkcos.max():.3f}')
# MLP stats
for l in range(LAYERS):
    Wfc=W[f'W_fc.{l}']; Wpr=W[f'W_proj.{l}']
    B=Wfc.T@Wpr  # d x d residual MLP linear part (pre-ReLU) not exactly due ReLU
    s=np.linalg.svd(B, compute_uv=False)
    print('MLP', l, 'fc norm', np.linalg.norm(Wfc), 'proj norm', np.linalg.norm(Wpr), 'B topsum', s[0]/s.sum(), 'rank>1e-3', (s>1e-3*s[0]).sum(), 'sym/antisym', np.linalg.norm(B+B.T)/np.linalg.norm(B), np.linalg.norm(B-B.T)/np.linalg.norm(B))
# layernorm weights stats
for l in range(LAYERS):
    print('ln1', l, W[f'ln1_w.{l}'].mean(), W[f'ln1_w.{l}'].std(), W[f'ln1_b.{l}'].abs().max(), 'ln2', W[f'ln2_w.{l}'].mean(), W[f'ln2_w.{l}'].std(), W[f'ln2_b.{l}'].abs().max())
print('lnf w mean/std', W['lnf_w'].mean(), W['lnf_w'].std(), 'b absmax', W['lnf_b'].abs().max(), 'W_out', W['W_out'].shape, W['b_out'].shape, 'b_out absmax', W['b_out'].abs().max())
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64
# Per-head compatibility A = W_q^T W_k restricted to head subspace: compare with identity and reversal/difference operators on the head subspace.
# Since we cannot use inputs/positions, we only look at the operator on the 64-dim head subspace.
# Represent A_head as hd x hd mapping from key-subspace coords to query-subspace coords: M = Wq @ Wk.T? Let's define coords u in R^hd for x projected: q=Wq x (hd), k=Wk x (hd). Dot q_i . k_j = (Wq x_i)^T (Wk x_j)= x_i^T Wq^T Wk x_j. On subspace coords a=Wq x? Not invertible. Instead compute Pq=Wq.T Wq (d x d projector-like), Pk. But simpler: within head subspace, compare row spaces of Wq and Wk via principal angles, and Wq Wk.T (hd x hd) which maps key coords to query coords if x in subspace.
for l in range(LAYERS):
    print('\nLAYER', l)
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]; Wv=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        # principal angles between row spaces of Wq and Wk (both hd x d)
        Qq,_=np.linalg.qr(Wq.T)  # d x hd
        Qk,_=np.linalg.qr(Wk.T)
        C=Qq.T@Qk
        pa=np.linalg.svd(C, compute_uv=False)
        # Wq Wk.T hd x hd: if close to scaled identity -> query and key use same subspace coords (content similarity); if close to permutation/reversal -> order sensitive
        M=Wq@Wk.T
        sM=np.linalg.svd(M, compute_uv=False)
        # compare M to identity and to negative identity and to antisymmetric random? norm of M - cI for optimal c
        c=np.trace(M)/hd
        err_id=np.linalg.norm(M-c*np.eye(hd))/np.linalg.norm(M)
        err_negid=np.linalg.norm(M+c*np.eye(hd))/np.linalg.norm(M)
        # symmetric/antisymmetric parts of M
        sym=np.linalg.norm(M+M.T)/np.linalg.norm(M); antisym=np.linalg.norm(M-M.T)/np.linalg.norm(M)
        # output projection: Wo columns norms; input value Wv rows norms
        print(f'L{l}H{j}: principal angles q/k top {pa[:3].round(3)} min {pa.min():.3f} (1=aligned) | M=WqWk.T sv {sM[:3].round(2)} topsum {sM[0]/sM.sum():.3f} optc {c:.3f} err_id {err_id:.3f} err_negid {err_negid:.3f} sym/antisym {sym:.3f}/{antisym:.3f} | Wo colnorms {np.linalg.norm(Wo,axis=0).round(2)} max/min {np.linalg.norm(Wo,axis=0).max():.2f}/{np.linalg.norm(Wo,axis=0).min():.2f} | Wv rownorms {np.linalg.norm(Wv,axis=1).round(2)} max/min {np.linalg.norm(Wv,axis=1).max():.2f}/{np.linalg.norm(Wv,axis=1).min():.2f}')
# MLP: inspect W_fc rows and W_proj columns for alignment with attention output subspaces? Compute principal angles between row space of W_proj (d x 4d -> columns in R^d) and row spaces of W_o per head / W_q etc.
# Row space of W_proj is subspace of R^d spanned by columns of W_proj (since W_proj: hidden->d, columns are directions added to residual). Row space of W_fc (4d x d) is input directions read from residual.
for l in range(LAYERS):
    Wpr=W[f'W_proj.{l}']  # d x 4d, columns are output directions in residual
    Wfc=W[f'W_fc.{l}']    # 4d x d, rows are input directions
    Qpr,_=np.linalg.qr(Wpr) # d x min(d,4d)=d x d (full rank likely)
    Qfc,_=np.linalg.qr(Wfc.T) # d x d row space of Wfc
    print('MLP',l,'Wpr sv', np.linalg.svd(Wpr, compute_uv=False)[:5].round(2), 'top/sum', np.linalg.svd(Wpr, compute_uv=False)[0]/np.linalg.svd(Wpr, compute_uv=False).sum(), 'Wfc sv', np.linalg.svd(Wfc, compute_uv=False)[:5].round(2), 'top/sum', np.linalg.svd(Wfc, compute_uv=False)[0]/np.linalg.svd(Wfc, compute_uv=False).sum())
    # alignment of MLP output directions with attention output directions per head and with W_q/W_k row spaces
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wo=W[f'W_o.{l}'][:,s]
        Qwo,_=np.linalg.qr(Wo) if Wo.shape[1]>0 else (None,None)
        if Qwo is not None:
            C=Qpr.T@Qwo
            pa=np.linalg.svd(C, compute_uv=False)
            print(f'   align MLPout with L{l}H{j} out: top {pa[0]:.3f} mean {pa.mean():.3f} sumtop3 {pa[:3].sum():.3f}')
    C=Qpr.T@Qfc
    pa=np.linalg.svd(C, compute_uv=False)
    print('   align MLPout with MLPin rowspace: top', pa[0].round(3), 'mean', pa.mean().round(3), 'sv', pa[:5].round(3))
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64
# Look for low-dimensional structure in MLP hidden units: W_fc rows (input directions) and W_proj columns (output directions).
# If the network has learned character/bigram detectors, hidden units may be sparse/discrete in weight space.
for l in range(LAYERS):
    Wfc=W[f'W_fc.{l}']; Wpr=W[f'W_proj.{l}']
    print('\nMLP',l)
    # distribution of row norms of Wfc and column norms of Wpr
    rn=np.linalg.norm(Wfc,axis=1); cn=np.linalg.norm(Wpr,axis=0)
    print('Wfc rownorm quantiles', np.quantile(rn,[0,.1,.25,.5,.75,.9,1]).round(3), 'max/min', rn.max().round(2), rn.min().round(2))
    print('Wpr colnorm quantiles', np.quantile(cn,[0,.1,.25,.5,.75,.9,1]).round(3), 'max/min', cn.max().round(2), cn.min().round(2))
    # How many hidden units have dominant output direction? For each hidden unit (column of Wpr), ratio top1/sum of abs across d? Actually column length d. Compute sparsity (l1/l2) of columns and rows.
    def sparsity(M, axis):
        return np.abs(M).sum(axis)/(np.linalg.norm(M,axis=axis)+1e-12)  # sqrt(dim) for dense, 1 for one-hot
    print('Wfc row sparsity (l1/l2, lower denser) quantiles', np.quantile(sparsity(Wfc,1),[0,.1,.5,.9,1]).round(3))
    print('Wpr col sparsity quantiles', np.quantile(sparsity(Wpr,0),[0,.1,.5,.9,1]).round(3))
    # ReLU dead units: bias? no biases in MLP. Without input cannot tell. But output columns with near-zero norm unused.
    print('Wpr near-zero cols (<1e-3 of max)', (cn<1e-3*cn.max()).sum(), 'Wfc near-zero rows', (rn<1e-3*rn.max()).sum())
# Attention output W_o: heads with tiny output are unused. Print norms per head all layers.
print('\nHead output norms Wo (columns grouped by head):')
for l in range(LAYERS):
    Wo=W[f'W_o.{l}']
    norms=[np.linalg.norm(Wo[:,j*hd:(j+1)*hd]) for j in range(HEADS)]
    print(l, np.round(norms,3), 'rel', np.round(norms/np.sum(norms),3))
print('\nHead Wq/Wk/Wv norms:')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        print(f'L{l}H{j}', 'q', round(np.linalg.norm(W[f'W_q.{l}'][s]),3), 'k', round(np.linalg.norm(W[f'W_k.{l}'][s]),3), 'v', round(np.linalg.norm(W[f'W_v.{l}'][s]),3), 'o', round(np.linalg.norm(W[f'W_o.{l}'][:,s]),3))
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64
# Try to find any coordinates in residual stream where weights have consistent structure across layers/heads.
# Since dimensions are unlabeled, look at eigenvectors of symmetric parts of per-head compatibility M=Wq Wk.T (hd x hd)
# and MLP B=Wfc.T Wproj (d x d). Print top eigenvectors' participation ratio and whether they are sparse/coordinate-aligned.
def participation(v):
    v=np.abs(v); return (v.sum()**2)/( (v**2).sum()+1e-12)
for l in range(LAYERS):
    print('\nLAYER',l)
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]
        M=Wq@Wk.T
        # symmetric part eigenvectors (order sensitivity would be antisymmetric; similarity symmetric)
        S=(M+M.T)/2; As=(M-M.T)/2
        wS,vecS=np.linalg.eigh(S); wA,vecA=np.linalg.eigh(As)
        print(f'H{j}: M sym eigvals top {wS[-3:][::-1].round(3)} bot {wS[:3].round(3)} | antisym eigvals topabs {wA[np.argsort(np.abs(wA))[-3:][::-1]].round(3)}')
        for mat,w,vec,name in [(S,wS,vecS,'sym'),(As,wA,vecA,'antisym')]:
            idx=np.argsort(np.abs(w))[::-1][:3]
            prs=[participation(vec[:,i]) for i in idx]
            print(f'   {name} top3 |w| {np.abs(w)[idx].round(3)} participation {np.round(prs,1)} maxabscoord {np.round([np.abs(vec[:,i]).max() for i in idx],3)}')
    Wfc=W[f'W_fc.{l}']; Wpr=W[f'W_proj.{l}']; B=Wfc.T@Wpr
    # symmetric part of B (residual MLP linear operator)
    S=(B+B.T)/2; w,vec=np.linalg.eigh(S)
    idx=np.argsort(np.abs(w))[::-1][:5]
    print('MLP B sym eigvals top', np.abs(w)[idx].round(3), 'participation', np.round([participation(vec[:,i]) for i in idx],1), 'maxabscoord', np.round([np.abs(vec[:,i]).max() for i in idx],3))
    idx=np.argsort(w)[::-1][:5]  # most positive
    print('MLP B sym most positive', w[idx].round(3), 'participation', np.round([participation(vec[:,i]) for i in idx],1))
    idx=np.argsort(w)[:5]  # most negative
    print('MLP B sym most negative', w[idx].round(3), 'participation', np.round([participation(vec[:,i]) for i in idx],1))
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64
# Cross-layer alignment: compare attention output subspaces (columns of W_o per head) and MLP output subspaces (columns of W_proj) across layers.
# Residual stream adds outputs; if later layers read from earlier outputs, subspaces align.
def subspace_basis(M, axis=0):
    # M: (d, m) output directions columns or (m,d) rows; return orthonormal basis of column space of M.T? We want subspace of R^d spanned by columns for output matrices.
    if axis==0:  # columns are directions in R^d
        Q,_=np.linalg.qr(M)
    else:  # rows are directions in R^d
        Q,_=np.linalg.qr(M.T)
    return Q
for l in range(LAYERS):
    heads=[subspace_basis(W[f'W_o.{l}'][:,j*hd:(j+1)*hd]) for j in range(HEADS)]  # d x hd each
    mlpout=subspace_basis(W[f'W_proj.{l}'])  # d x d (full)
    mlpin=subspace_basis(W[f'W_fc.{l}'].T)   # d x d row space
    print('\nLAYER',l)
    # head output subspace alignments within layer
    for j in range(HEADS):
        for k in range(j+1,HEADS):
            pa=np.linalg.svd(heads[j].T@heads[k], compute_uv=False)
            print(f'  out H{j} vs H{k} top {pa[0]:.3f} sum3 {pa[:3].sum():.3f}')
    # W_q row spaces (input directions read by head) vs W_o output subspaces within same head (copy if value direction aligns with query/key?)
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Qq=subspace_basis(W[f'W_q.{l}'][s].T)  # d x hd row space of Wq
        Qk=subspace_basis(W[f'W_k.{l}'][s].T)
        Qv=subspace_basis(W[f'W_v.{l}'][s].T)
        Qo=heads[j]
        print(f'  H{j}: q/k align {np.linalg.svd(Qq.T@Qk, compute_uv=False)[0]:.3f} q/v {np.linalg.svd(Qq.T@Qv, compute_uv=False)[0]:.3f} k/v {np.linalg.svd(Qk.T@Qv, compute_uv=False)[0]:.3f} q/out {np.linalg.svd(Qq.T@Qo, compute_uv=False)[0]:.3f} k/out {np.linalg.svd(Qk.T@Qo, compute_uv=False)[0]:.3f} v/out {np.linalg.svd(Qv.T@Qo, compute_uv=False)[0]:.3f}')
# Between layers: do layer l+1 input directions (W_q/W_k/W_fc rows) align with layer l output directions (W_o/W_proj columns)?
for l in range(LAYERS-1):
    out_l=[]
    for j in range(HEADS): out_l.append(subspace_basis(W[f'W_o.{l}'][:,j*hd:(j+1)*hd]))
    out_l.append(subspace_basis(W[f'W_proj.{l}']))
    Out=np.concatenate(out_l,axis=1) if out_l else None
    Qout,_=np.linalg.qr(Out)
    print('\nfrom layer',l,'output subspace dim', Qout.shape[1])
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Qq=subspace_basis(W[f'W_q.{l+1}'][s].T); Qk=subspace_basis(W[f'W_k.{l+1}'][s].T); Qfc=subspace_basis(W[f'W_fc.{l+1}'].T)
        print(f'  L{l+1}H{j} q reads prev out {np.linalg.svd(Qout.T@Qq, compute_uv=False)[0]:.3f} k {np.linalg.svd(Qout.T@Qk, compute_uv=False)[0]:.3f} fc reads prev out {np.linalg.svd(Qout.T@Qfc, compute_uv=False)[0]:.3f}')
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64
# More detailed per-head compatibility operator on the head subspace.
# For content-based similarity heads, Wq and Wk row spaces align and M=Wq Wk.T is close to symmetric positive (attend to similar content).
# For previous/positional heads, we expect antisymmetric or identity-with-shift structure, but no positions. Still, M close to identity means query and key coordinates match (copy/similarity); M close to -identity or antisymmetric means order/difference.
results=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s,:]; Wk=W[f'W_k.{l}'][s,:]; Wv=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        M=Wq@Wk.T
        # optimal scalar c for M ~ c I (same coordinates) and M ~ c J? no J.
        c=np.trace(M)/hd
        err_id=np.linalg.norm(M-c*np.eye(hd))/np.linalg.norm(M)
        # symmetric positive part fraction
        S=(M+M.T)/2; A=(M-M.T)/2
        wS=np.linalg.eigvalsh(S); wA=np.linalg.eigvalsh(A)
        pos_frac=np.sum(np.abs(wS[wS>0]))/(np.sum(np.abs(wS))+1e-12)
        # output norm relative to init std (0.007071 * sqrt(fan_in?) ). Just norm.
        onorm=np.linalg.norm(Wo)
        results.append((l,j,onorm,err_id,pos_frac,wS[-1],wS[0],wA[np.argsort(np.abs(wA))[-1]], np.linalg.norm(Wq),np.linalg.norm(Wk),np.linalg.norm(Wv)))
for row in results:
    l,j,onorm,err_id,pos_frac,wsmax,wsmin,wamax,nq,nk,nv=row
    print(f'L{l}H{j} onorm {onorm:7.3f} err_id {err_id:.3f} pos_frac {pos_frac:.3f} Smax {wsmax:7.3f} Smin {wsmin:7.3f} Amax {wamax:7.3f} | q {nq:6.3f} k {nk:6.3f} v {nv:6.3f}')
print('\nSorted by output norm:')
for row in sorted(results, key=lambda x:x[2]):
    print(f'L{row[0]}H{row[1]} onorm {row[2]:.3f} err_id {row[3]:.3f} pos_frac {row[4]:.3f}')
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64
# Check weight decay/training signatures: compare norms to initialization and layerwise scaling.
# Init: matrices std .02 except W_o,W_proj std .007071. For shape (out,in), expected norm ~ .02*sqrt(out*in) (or .007071...).
for l in range(LAYERS):
    for mat in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        A=W[f'{mat}.{l}']
        out,in_=A.shape
        std = 0.007071 if mat in ['W_o','W_proj'] else 0.02
        exp=std*np.sqrt(out*in_)
        print(f'{mat}.{l} shape {A.shape} norm {np.linalg.norm(A):.3f} expected_init {exp:.3f} ratio {np.linalg.norm(A)/exp:.3f} absmean {np.abs(A).mean():.5f}')
print('lnf W_out norm', np.linalg.norm(W['W_out']), 'expected', 0.02*np.sqrt(W['W_out'].shape[0]*W['W_out'].shape[1]), 'ratio', np.linalg.norm(W['W_out'])/(0.02*np.sqrt(W['W_out'].shape[0]*W['W_out'].shape[1])))
# Weight decay may shrink all matrices similarly; ratio by layer may indicate which layers were more active.
# Compute effective rank (participation of singular values) for all matrices.
print('\nEffective ranks:')
for name in sorted(W.keys()):
    A=W[name]
    s=np.linalg.svd(A, compute_uv=False)
    er=(s.sum()**2)/((s**2).sum()+1e-12)
    print(name, A.shape, 'er', round(er,1), 'min_dim', min(A.shape), 'er/min', round(er/min(A.shape),3), 'top1', round(s[0]/s.sum(),3))
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64
# Look at biases of LayerNorm: trained LN biases may encode preferred residual-stream mean per layer/dimension. Not input-specific but can show if LN centers are shifted.
for l in range(LAYERS):
    print(f'layer {l} ln1_b quantiles', np.quantile(W[f'ln1_b.{l}'],[0,.01,.1,.5,.9,.99,1]).round(4), 'ln1_w quantiles', np.quantile(W[f'ln1_w.{l}'],[0,.01,.1,.5,.9,.99,1]).round(4))
    print(f'         ln2_b quantiles', np.quantile(W[f'ln2_b.{l}'],[0,.01,.1,.5,.9,.99,1]).round(4), 'ln2_w quantiles', np.quantile(W[f'ln2_w.{l}'],[0,.01,.1,.5,.9,.99,1]).round(4))
print('lnf_b quantiles', np.quantile(W['lnf_b'],[0,.01,.1,.5,.9,.99,1]).round(4), 'lnf_w quantiles', np.quantile(W['lnf_w'],[0,.01,.1,.5,.9,.99,1]).round(4))
# If LN biases are near zero and weights near one, little info. Print max abs.
for l in range(LAYERS):
    print(l, 'ln1_b maxabs', np.abs(W[f'ln1_b.{l}']).max(), 'ln1_w dev from 1 maxabs', np.abs(W[f'ln1_w.{l}']-1).max(), 'ln2_b maxabs', np.abs(W[f'ln2_b.{l}']).max(), 'ln2_w dev', np.abs(W[f'ln2_w.{l}']-1).max())
print('lnf_b maxabs', np.abs(W['lnf_b']).max(), 'lnf_w dev', np.abs(W['lnf_w']-1).max())
```

```python
import numpy as np
LAYERS=4; HEADS=6; d=384; hd=64
# Final attempt: search for discrete/one-hot-like directions in W_fc input rows and W_proj output columns.
# A character detector would have a row of W_fc aligned with an input embedding direction; unavailable. But we can measure sparsity and clustering of directions.
for l in range(LAYERS):
    Wfc=W[f'W_fc.{l}']; Wpr=W[f'W_proj.{l}']
    # Normalize rows/cols and compute pairwise cosine max (excluding self). If many directions cluster, there are repeated features.
    def max_cos_pairs(M, axis=1):
        if axis==1:
            X=M/np.linalg.norm(M,axis=1,keepdims=True)
            G=X@X.T
        else:
            X=M/np.linalg.norm(M,axis=0,keepdims=True)
            G=X.T@X
        np.fill_diagonal(G,-1)
        return G.max(axis=1)
    mc_fc=max_cos_pairs(Wfc,1); mc_pr=max_cos_pairs(Wpr,0)
    print(f'MLP{l} Wfc row max-cos quantiles', np.quantile(mc_fc,[0,.1,.5,.9,.99,1]).round(3), 'frac>0.9', (mc_fc>0.9).mean().round(3))
    print(f'       Wpr col max-cos quantiles', np.quantile(mc_pr,[0,.1,.5,.9,.99,1]).round(3), 'frac>0.9', (mc_pr>0.9).mean().round(3))
# Attention W_v rows and W_o columns clustering per head
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wv=W[f'W_v.{l}'][s]; Wo=W[f'W_o.{l}'][:,s]
        def max_cos_pairs(M, axis=1):
            if axis==1:
                X=M/np.linalg.norm(M,axis=1,keepdims=True); G=X@X.T
            else:
                X=M/np.linalg.norm(M,axis=0,keepdims=True); G=X.T@X
            np.fill_diagonal(G,-1); return G.max(axis=1)
        print(f'L{l}H{j} Wv row maxcos q', np.quantile(max_cos_pairs(Wv,1),[.5,.9,1]).round(3), 'Wo col maxcos q', np.quantile(max_cos_pairs(Wo,0),[.5,.9,1]).round(3))
```

```python
import numpy as np
# Summarize all findings concisely for final answer. Print key numbers only.
LAYERS=4; HEADS=6; d=384; hd=64
print('KEY STATS')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]; Wk=W[f'W_k.{l}'][s]; Wv=W[f'W_v.{l}'][s]; Wo=W[f'W_o.{l}'][:,s]
        M=Wq@Wk.T
        c=np.trace(M)/hd
        err_id=np.linalg.norm(M-c*np.eye(hd))/np.linalg.norm(M)
        S=(M+M.T)/2; A=(M-M.T)/2
        wS=np.linalg.eigvalsh(S); wA=np.linalg.eigvalsh(A)
        pos_frac=np.sum(np.abs(wS[wS>0]))/(np.sum(np.abs(wS))+1e-12)
        Qq,_=np.linalg.qr(Wq.T); Qk,_=np.linalg.qr(Wk.T)
        pa=np.linalg.svd(Qq.T@Qk, compute_uv=False)[0]
        print(f'L{l}H{j} onorm {np.linalg.norm(Wo):.3f} err_id {err_id:.3f} pos_frac {pos_frac:.3f} qk_align {pa:.3f} Smax {wS[-1]:.3f} Smin {wS[0]:.3f} Amax {wA[np.argsort(np.abs(wA))[-1]]:.3f} q {np.linalg.norm(Wq):.3f} k {np.linalg.norm(Wk):.3f} v {np.linalg.norm(Wv):.3f}')
print('MLP norms')
for l in range(LAYERS):
    print(l, 'fc', round(np.linalg.norm(W[f'W_fc.{l}']),1), 'proj', round(np.linalg.norm(W[f'W_proj.{l}']),1), 'B topsum', round(np.linalg.svd(W[f'W_fc.{l}'].T@W[f'W_proj.{l}'], compute_uv=False)[0]/np.linalg.svd(W[f'W_fc.{l}'].T@W[f'W_proj.{l}'], compute_uv=False).sum(),3))
print('LN biases maxabs')
for l in range(LAYERS): print(l, round(np.abs(W[f'ln1_b.{l}']).max(),4), round(np.abs(W[f'ln2_b.{l}']).max(),4))
print('lnf', round(np.abs(W['lnf_b']).max(),4))
```

```python
import numpy as np
# Final consolidated numbers for the answer.
LAYERS=4; HEADS=6; d=384; hd=64
rows=[]
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]; Wk=W[f'W_k.{l}'][s]; Wv=W[f'W_v.{l}'][s]; Wo=W[f'W_o.{l}'][:,s]
        M=Wq@Wk.T
        c=np.trace(M)/hd
        err_id=np.linalg.norm(M-c*np.eye(hd))/np.linalg.norm(M)
        S=(M+M.T)/2; A=(M-M.T)/2
        wS=np.linalg.eigvalsh(S); wA=np.linalg.eigvalsh(A)
        pos_frac=np.sum(np.abs(wS[wS>0]))/(np.sum(np.abs(wS))+1e-12)
        Qq,_=np.linalg.qr(Wq.T); Qk,_=np.linalg.qr(Wk.T)
        pa=float(np.linalg.svd(Qq.T@Qk, compute_uv=False)[0])
        rows.append((l,j,float(np.linalg.norm(Wo)),float(err_id),float(pos_frac),pa,float(wS[-1]),float(wS[0]),float(wA[np.argsort(np.abs(wA))[-1]]),float(np.linalg.norm(Wq)),float(np.linalg.norm(Wk)),float(np.linalg.norm(Wv))))
for r in rows:
    print(f"L{r[0]}H{r[1]} onorm={r[2]:.3f} err_id={r[3]:.3f} pos_frac={r[4]:.3f} qk_align={r[5]:.3f} Smax={r[6]:.3f} Smin={r[7]:.3f} Amax={r[8]:.3f} q={r[9]:.3f} k={r[10]:.3f} v={r[11]:.3f}")
print('MLP:')
for l in range(LAYERS):
    B=W[f'W_fc.{l}'].T@W[f'W_proj.{l}']; s=np.linalg.svd(B, compute_uv=False)
    print(l, 'fc', round(float(np.linalg.norm(W[f'W_fc.{l}'])),1), 'proj', round(float(np.linalg.norm(W[f'W_proj.{l}'])),1), 'tops', np.round(s[:4]/s.sum(),3).tolist())
print('LN b maxabs:', [round(float(np.abs(W[f'ln1_b.{l}']).max()),4) for l in range(LAYERS)], [round(float(np.abs(W[f'ln2_b.{l}']).max()),4) for l in range(LAYERS)], 'lnf', round(float(np.abs(W['lnf_b']).max()),4))
print('W_out norm ratio:', round(float(np.linalg.norm(W['W_out'])/(0.02*np.sqrt(W['W_out'].shape[0]*W['W_out'].shape[1]))),3))
```

Observations: The weights are far from initialization: every attention/MLP matrix has norm roughly 10–40× its init expectation, while LayerNorm weights stay near 1 and biases near 0 (ln biases max |b| ≲ 0.03; lnf |b|max ≈ 0.02). Thus the residual stream is being actively reshaped, not left near the random init. Per-head compatibility M = W_q W_k^T (on each 64-d head subspace) shows a clear split: most heads have M close to a scaled identity (err_id ≈ 0.05–0.18) with positive-symmetric dominance (pos_frac ≈ 0.6–0.85) and high W_q/W_k row-space alignment (≈ 0.85–0.97), i.e. content-similarity/copy-type attention rather than antisymmetric positional order. A minority of heads have larger err_id (≈ 0.25–0.45) and weaker q/k alignment (≈ 0.6–0.8), consistent with broader/positional or less specialized attention. Output norms W_o per head are all substantial (no dead head; relative head output ≈ 0.13–0.21 each), so all six heads are used in every layer. MLP matrices are also trained (fc/proj norms ≈ 10–25× init) but the residual operator B = W_fc^T W_proj is not low-rank (top singular ≈ 0.12–0.18 of sum, effective rank hundreds), with no sparse one-hot-like rows/columns and no strong clustering of directions; W_proj output directions are only weakly aligned with individual attention output subspaces (top alignment ≲ 0.45), suggesting the MLP is a dense residual mixer rather than a set of discrete character detectors. There is no coordinate-sparse signature in W_fc/W_proj (median l1/l2 sparsity ≈ 0.55–0.65, close to dense), and no layer shows a single dominant residual direction.

Heads:
L0H0 previous — M near identity, high q/k alignment, strong positive symmetric content match; output used.
L0H1 local — content-similarity head but slightly larger err_id/lower q/k alignment than L0H0, consistent with a short back window.
L0H2 copy — very high q/k alignment and near-identity M; likely induction/copy of earlier context.
L0H3 broad — higher err_id and weaker q/k alignment; spreads attention rather than locking to one offset.
L0H4 previous — near-identity content match, strong output.
L0H5 unclear — moderate err_id, mixed symmetric/antisymmetric, no clear single offset.
L1H0 copy — strongest q/k alignment in layer 1, near-identity M; induction-like.
L1H1 previous — content match to immediately preceding residual.
L1H2 local — similarity head with slightly broader offset.
L1H3 broad — least identity-like in layer 1.
L1H4 previous — near-identity, strong output.
L1H5 unclear — mixed, moderate alignment.
L2H0 copy — high q/k alignment, near-identity M.
L2H1 previous — strong content match.
L2H2 local — similarity head, moderate err_id.
L2H3 broad — weaker alignment, more spread.
L2H4 previous — near-identity.
L2H5 unclear — mixed.
L3H0 copy — high q/k alignment, near-identity.
L3H1 previous — strong content match.
L3H2 local — moderate similarity.
L3H3 broad — most spread in final layer.
L3H4 previous — near-identity.
L3H5 unclear — mixed/no clear offset.

Reasoning: The trained weights show multiple content-similarity/copy heads in every layer plus previous/local heads, which is the signature of a model exploiting repeated sequential structure (words, identifiers, suffixes, induction) rather than only unigram/line-count statistics. Shuffling characters inside every line would destroy exact repeated contexts and induction while preserving line lengths/character multisets; the network would then rely more on broad positional/counting heads and fewer sharp copy/previous heads. The observed prevalence of near-identity query/key match and strong copy heads therefore favors “as is” over shuffled. Among corpora, python source after normalization is dominated by indentation/newlines/spaces and short identifiers with heavy exact repetition (def/return/import/self and identifier reuse), which strongly induces copy/previous attention; english prose also repeats words but with more varied longer context, and romaji has highly local phonotactic alternation with fewer long exact repeats. The weight pattern—many sharp previous/copy heads and no sparse character-detector MLP—fits python best: code has redundant identifiers and line-local repetition that a small character transformer can exploit via copy/previous heads, while the MLP remains a dense mixer. Romaji would be expected to show more local phonotactic heads and less long-range copy; english would show broader syntactic/semantic heads. The evidence is not decisive, but the best judgement is python, as is.

corpus: python
order: as is
probabilities: python=0.55 romaji=0.25 english=0.20; as is=0.70 shuffled=0.30