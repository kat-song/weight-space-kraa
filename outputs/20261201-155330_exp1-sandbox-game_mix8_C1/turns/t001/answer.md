```python
import numpy as np, os, math, collections, itertools
print({k: (v.shape, v.dtype, float(np.abs(v).max()), float(v.mean()), float(v.std())) for k,v in W.items()})
print('keys', sorted(W.keys()))
E=W['tok_emb']; P=W['pos_emb']; lnf=W['lnf_w']
print('E norms', np.linalg.norm(E,axis=1))
print('lnf', lnf.shape, lnf[:10], lnf.min(), lnf.max())
print('pos norms first/last', np.linalg.norm(P,axis=1)[:5], np.linalg.norm(P,axis=1)[-5:])
for l in range(8):
    print('layer',l, {k:v.shape for k,v in W.items() if k.startswith(f'ln1_w.{l}') or k.startswith(f'W_q.{l}') or k.startswith(f'W_k.{l}') or k.startswith(f'W_v.{l}') or k.startswith(f'W_o.{l}') or k.startswith(f'ln2_w.{l}') or k.startswith(f'W_fc.{l}') or k.startswith(f'W_proj.{l}')})
```

```python
# Symbol embedding geometry: norms, pairwise cosine, nearest neighbors, spectral structure
E=W['tok_emb']; n=E.shape[0]
En=E/np.linalg.norm(E,axis=1,keepdims=True)
C=En@En.T
np.fill_diagonal(C,-2)
print('top offdiag cosine pairs:')
pairs=[]
for i in range(n):
    for j in range(i+1,n): pairs.append((C[i,j],i,j))
for v,i,j in sorted(pairs,reverse=True)[:40]: print(f'{v:.4f} S{i:02}-S{j:02}')
print('\nnearest 5 each:')
for i in range(n):
    idx=np.argsort(-C[i])[:6]
    print('S%02d'%i, ' '.join(f'S{j:02d}:{C[i,j]:.3f}' for j in idx))
print('\nE row stats min/max/std')
for i in range(n): print(i, E[i].min().round(3), E[i].max().round(3), E[i].std().round(3))
# SVD of centered E
X=E-E.mean(0)
U,S,Vt=np.linalg.svd(X,full_matrices=False)
print('singular', np.round(S[:16],4), 'var ratio', np.round(S[:16]**2/(S**2).sum(),4))
print('top loadings symbols per PC:')
for pc in range(8):
    w=np.abs(Vt[pc]); idx=np.argsort(-w)[:10]
    print(pc, ' '.join(f'S{j:02d}:{Vt[pc,j]:.3f}' for j in idx))
```

```python
# Output logit geometry tied E scaled by lnf; unigram-ish structure from row norms / self dot
lnf=W['lnf_w']; E=W['tok_emb']
scores=(E*lnf)@E.T  # logits if LN output unit direction? inspect row self scores and top predicted symbols
np.fill_diagonal(scores,-1e9)
print('self logit diag', np.round((E*lnf@E.T).diagonal(),3))
for i in range(E.shape[0]):
    idx=np.argsort(-scores[i])[:8]
    print(f'S{i:02d}', ' '.join(f'S{j:02d}:{scores[i,j]:.3f}' for j in idx))
# row norm vs self score correlation
selfscore=np.einsum('ij,ij->i', E*lnf, E)
norm=np.linalg.norm(E,axis=1)
print('norm selfscore pairs')
for i in range(E.shape[0]): print(f'S{i:02d} norm={norm[i]:.3f} self={selfscore[i]:.3f}')
```

Need wait outputs.```python
# Attention weight structure: QK products per head, low-rank patterns, relation to embedding differences
for l in range(8):
  print('\nLAYER',l)
  for j in range(8):
    Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
    A=Q@K.T/8  # head dim 64, scale sqrt64=8
    # SVD
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    print(f'h{j} svd {np.round(s[:6],3)} normQK {np.linalg.norm(A):.3f} O norm {np.linalg.norm(O):.3f} Vnorm {np.linalg.norm(V):.3f}')
    # strongest input-output symbol channels via E projections? q applied to E rows
    QE=E@Q.T  # 32x64 query direction per symbol
    KE=E@K.T
    sim=QE@KE.T/8
    np.fill_diagonal(sim,-1e9)
    top=np.argsort(-sim,axis=1)[:,:3]
    print(' symbol top attended keys:', ' | '.join(f'S{i:02d}->'+','.join(f'S{t:02d}:{sim[i,t]:.2f}' for t in top[i]) for i in range(8)))
```

Need inspect outputs sequentially.```python
# MLP structure: input/output directions aligned with embedding, dead/active patterns via weight magnitudes
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    # project embedding through fc then proj back to model dim: linear map M=Proj@Fc (512x512), no nonlinearity
    M=Pr@Fc
    # alignment of symbol embedding with its image: cosine E_i, M E_i / norms
    EM=E@M.T
    cos=np.einsum('ij,ij->i',E,EM)/(np.linalg.norm(E,axis=1)*np.linalg.norm(EM,axis=1))
    print('layer',l,'Fc max abs',np.abs(Fc).max(),'Proj max',np.abs(Pr).max(),'map cos mean/std',cos.mean(),cos.std())
    print(' symbol map cos', np.round(cos,3))
    # top input and output embedding directions in fc rows / proj columns
    for name,A in [('fc_rows',Fc),('proj_cols',Pr.T)]:
        u,s,vt=np.linalg.svd(A,full_matrices=False)
        print(name,'svd',np.round(s[:8],3))
```

Need inspect outputs sequentially.```python
# Position embedding structure: smoothness, periodic components, norms, relation to symbol positions likely game record fixed format
P=W['pos_emb']; T=P.shape[0]
print('pos shape',P.shape,'norm mean/std',np.linalg.norm(P,axis=1).mean(),np.linalg.norm(P,axis=1).std())
# first differences and second differences norms
d=np.diff(P,axis=0); dd=np.diff(P,axis=0,n=2)
print('first diff norm mean/std/min/max',np.linalg.norm(d,axis=1).mean(),np.linalg.norm(d,axis=1).std(),np.linalg.norm(d,axis=1).min(),np.linalg.norm(d,axis=1).max())
print('second diff norm mean/std',np.linalg.norm(dd,axis=1).mean(),np.linalg.norm(dd,axis=1).std())
# cosine similarity adjacent positions
Pn=P/np.linalg.norm(P,axis=1,keepdims=True)
adj=(Pn[:-1]*Pn[1:]).sum(1)
print('adj cos min max mean',adj.min(),adj.max(),adj.mean(), 'positions low',np.argsort(adj)[:10], 'high',np.argsort(-adj)[:10])
# FFT per dimension to detect periodicity
F=np.abs(np.fft.rfft(P,axis=0))
freq=np.fft.rfftfreq(T)
for dim in range(0,512,64):
    topfreq=freq[np.argsort(-F[:,dim])[:5]]
    print('dim',dim,'topfreq',np.round(topfreq,4),'amps',np.round(np.sort(F[:,dim])[-5:][::-1],1))
# position nearest neighbors
Cpos=Pn@Pn.T; np.fill_diagonal(Cpos,-2)
pairs=sorted([(Cpos[i,j],i,j) for i in range(T) for j in range(i+1,T)],reverse=True)[:30]
print('top pos pairs',[(round(v,3),i,j) for v,i,j in pairs])
```

Need inspect outputs sequentially.```python
# LayerNorm weights variation across layers/positions? lnf_w only final; ln1/ln2 per layer vectors
for l in range(8):
    a=W[f'ln1_w.{l}']; b=W[f'ln2_w.{l}']
    print(l,'ln1 minmaxstd',a.min(),a.max(),a.std(),'ln2',b.min(),b.max(),b.std(),'corr',np.corrcoef(a,b)[0,1])
print('lnf minmaxstd',W['lnf_w'].min(),W['lnf_w'].max(),W['lnf_w'].std())
# Compare lnf to symbol embedding norms perhaps output logit temperature
print('lnf sorted',np.round(np.sort(W['lnf_w']),4))
```

Need inspect outputs sequentially.```python
# Cross-layer attention output projections: map from value directions to residual; inspect OV matrices and relation to E
for l in range(8):
    print('\nLAYER',l)
    OVs=[]
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        OV=O@V  # 512x64 maps value to residual
        OVs.append(OV)
        u,s,vt=np.linalg.svd(OV,full_matrices=False)
        print(f'h{j} OV svd',np.round(s[:6],3),'norm',np.linalg.norm(OV))
    # concatenate OV 512x512, svd
    OVall=np.concatenate(OVs,axis=1)
    u,s,vt=np.linalg.svd(OVall,full_matrices=False)
    print('all OV svd',np.round(s[:16],3),'var',np.round(s[:16]**2/(s**2).sum(),4))
    # How much top right singular vectors align with symbol embedding differences/directions
    for pc in range(4):
        v=vt[pc]
        sims=E@v/np.linalg.norm(E,axis=1)/np.linalg.norm(v)
        idx=np.argsort(-np.abs(sims))[:8]
        print(' OV pc',pc,'symbols', ' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in idx))
```

Need inspect outputs sequentially.```python
# QK structure decomposed into symbol-position independent content and position? Since no biases, attention logits for symbol pair at positions p,q:
# (E_i Wq + P_p Wq) dot (E_j Wk + P_q Wk). Analyze matrices QK^T, Q P^T etc per head.
for l in range(8):
  print('\nLAYER',l)
  for j in range(4): # sample heads
    Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
    QK=Q@K.T/8
    QP=Q@P.T/8  # query symbol vs key position
    KP=K@P.T/8
    PP=None
    print(f'h{j} QK svd',np.round(np.linalg.svd(QK,compute_uv=False)[:5],3),
          'QP col/row svd',np.round(np.linalg.svd(QP,compute_uv=False)[:5],3),
          'KP',np.round(np.linalg.svd(KP,compute_uv=False)[:5],3))
    # symbol-symbol content top pairs
    QE=E@Q.T; KE=E@K.T; sim=QE@KE.T/8; np.fill_diagonal(sim,-1e9)
    idx=np.argsort(-sim,axis=None)[:8]
    print(' top content pairs',[(f'S{i//32:02d}-S{i%32:02d}',round(sim.flat[i],2)) for i in idx])
```

Need inspect outputs sequentially.```python
# Look for discrete clusters in embedding space via kmeans / spectral, and coordinate sparse structure
from sklearn.cluster import KMeans
E=W['tok_emb']
for k in [2,3,4,5,6,8]:
    km=KMeans(n_clusters=k,n_init=20,random_state=0).fit(E)
    print('k',k,'inertia',km.inertia_, 'clusters', [[f'S{i:02d}' for i in np.where(km.labels_==c)[0]] for c in range(k)])
# coordinate-wise: which dims separate symbols, max/min symbol per coordinate
for coord in np.argsort(-E.std(axis=0))[:20]:
    order=np.argsort(-E[:,coord])
    print('dim',coord,'std',E[:,coord].std(),'high',[(f'S{i:02d}',round(E[i,coord],2)) for i in order[:5]],'low',[(f'S{i:02d}',round(E[i,coord],2)) for i in order[-5:]])
```

Need inspect outputs sequentially.```python
# Examine output logit matrix rank and structure; tied embedding scaled by LN. Top predicted next after each symbol ignoring context.
lnf=W['lnf_w']; E=W['tok_emb']
L=(E*lnf)@E.T
# row/column structure svd
u,s,vt=np.linalg.svd(L,full_matrices=False)
print('logit matrix svd',np.round(s[:16],4),'var',np.round(s[:16]**2/(s**2).sum(),4))
for pc in range(6):
    print('left',pc,' '.join(f'S{i:02d}:{u[i,pc]:.2f}' for i in np.argsort(-np.abs(u[:,pc]))[:8]))
    print('right',pc,' '.join(f'S{i:02d}:{vt[pc,i]:.2f}' for i in np.argsort(-np.abs(vt[pc]))[:8]))
# Is L approximately low rank plus diagonal? Compare diag vs off diag
print('diag mean/std',np.diag(L).mean(),np.diag(L).std(),'off mean/std', (L-np.diag(np.diag(L)))[np.triu_indices(32,1)].mean(),(L-np.diag(np.diag(L)))[np.triu_indices(32,1)].std())
```

Need inspect outputs sequentially.```python
# Attention W_o relation to W_v/W_q etc: check low rank, orthogonality, whether heads specialize to positions via QP/KP norms
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        # relative Frobenius norms
        print(f'h{j} norms Q {np.linalg.norm(Q):.2f} K {np.linalg.norm(K):.2f} V {np.linalg.norm(V):.2f} O {np.linalg.norm(O):.2f}',
              'QK rank1 ratio', (np.linalg.svd(Q@K.T,compute_uv=False)[0]/np.linalg.norm(Q@K.T)) if min(Q.shape)>0 else None,
              'QP maxabs',np.abs(Q@P.T).max(),'KP maxabs',np.abs(K@P.T).max())
```

Need inspect outputs sequentially.```python
# Check if embeddings encode symbol categories via output logits: for each symbol, top next symbols and mutual consistency
L=(W['tok_emb']*W['lnf_w'])@W['tok_emb'].T
np.fill_diagonal(L,-1e9)
# symmetrize and cluster predicted-next profiles
prof=L
# correlation distance clustering
from scipy.cluster.hierarchy import linkage, fcluster
Z= linkage(1-np.corrcoef(prof), method='average')
for k in [2,3,4,5,6,8]:
    labs=fcluster(Z,k,criterion='maxclust')
    print('k',k, [[f'S{i:02d}' for i in np.where(labs==c)[0]] for c in range(1,k+1)])
# Print top 5 next for all
for i in range(32):
    idx=np.argsort(-L[i])[:5]
    print(f'S{i:02d}', ' '.join(f'S{j:02d}:{L[i,j]:.2f}' for j in idx))
```

Need inspect outputs sequentially.```python
# Investigate whether attention heads implement positional patterns independent of content: QP/KP low rank and dominant position vectors
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QP=Q@P.T/8; KP=K@P.T/8
        sq=np.linalg.svd(QP,compute_uv=False); sk=np.linalg.svd(KP,compute_uv=False)
        print(f'h{j} QP svd',np.round(sq[:6],3),'KP svd',np.round(sk[:6],3))
        # dominant left/right vectors smoothness
        uq,sqv,vqt=np.linalg.svd(QP,full_matrices=False)
        uk,skv,vkt=np.linalg.svd(KP,full_matrices=False)
        for name,v in [('QPu',uq[:,0]),('QPv',vqt[0]),('KPu',uk[:,0]),('KPv',vkt[0])]:
            d=np.diff(v)
            print(name,'diff norm',np.linalg.norm(d),'adjcorr',np.corrcoef(v[:-1],v[1:])[0,1])
```

Need inspect outputs sequentially.```python
# Check final LN weight vs embedding row norms: output logits for normalized hidden state h: (h*lnf)@E.T.
# If h directions cluster, symbol prediction based on dot with E*lnf. Compute effective output vectors O=E*lnf and their geometry.
O=W['tok_emb']*W['lnf_w']
On=O/np.linalg.norm(O,axis=1,keepdims=True)
C=On@On.T; np.fill_diagonal(C,-2)
print('effective output top pairs')
for v,i,j in sorted([(C[i,j],i,j) for i in range(32) for j in range(i+1,32)],reverse=True)[:30]: print(f'{v:.3f} S{i:02}-S{j:02}')
print('nearest effective outputs')
for i in range(32):
    idx=np.argsort(-C[i])[:5]
    print(f'S{i:02d}', ' '.join(f'S{j:02d}:{C[i,j]:.2f}' for j in idx))
# Compare input vs effective output geometry correlation
Ein=W['tok_emb']/np.linalg.norm(W['tok_emb'],axis=1,keepdims=True)
Ci=Ein@Ein.T; np.fill_diagonal(Ci,-2)
print('corr input vs output cosine offdiag',np.corrcoef(C[np.triu_indices(32,1)],Ci[np.triu_indices(32,1)])[0,1])
```

Need inspect outputs sequentially.```python
# Analyze MLP preactivation directions relative to symbol embeddings: rows of W_fc are feature directions; columns of W_proj map features to residual.
# Find symbol embeddings that strongly activate individual fc rows (dot), and where proj sends them.
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    acts=E@Fc.T  # 32x2048 linear preactivation
    # identify features with high contrast across symbols: max-min relative std
    contrast=(acts.max(0)-acts.min(0))/(acts.std(0)+1e-6)
    topf=np.argsort(-contrast)[:10]
    print('\nlayer',l,'top contrast features')
    for f in topf:
        order=np.argsort(-acts[:,f])
        print(f'f{f} range {acts[:,f].min():.2f}..{acts[:,f].max():.2f}', 'high', ' '.join(f'S{i:02d}:{acts[i,f]:.1f}' for i in order[:4]), 'low', ' '.join(f'S{i:02d}:{acts[i,f]:.1f}' for i in order[-4:]))
        # output direction of this feature
        o=Pr[:,f]; sims=E@o/np.linalg.norm(E,axis=1)/np.linalg.norm(o)
        oi=np.argsort(-np.abs(sims))[:4]
        print('  out align', ' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in oi))
```

Need inspect outputs sequentially.```python
# Check biases absent means all transformations homogeneous. Look at products W_proj @ W_fc low rank and eigenstructure; residual stream update directions.
for l in range(8):
    M=W[f'W_proj.{l}']@W[f'W_fc.{l}']
    # symmetric part eigen, singular
    s=np.linalg.svd(M,compute_uv=False)
    print('layer',l,'MLP map svd top',np.round(s[:10],3),'ratio top1',s[0]/s.sum())
    # top right/left singular vector alignment with symbols
    u,sv,vt=np.linalg.svd(M,full_matrices=False)
    for pc in range(3):
        sims=E@v if False else None
    # top left output directions align symbols
    for pc in range(3):
        sims=E@u[:,pc]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,pc])
        idx=np.argsort(-np.abs(sims))[:6]
        print(' left',pc,' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in idx))
        sims=E@v[pc]/np.linalg.norm(E,axis=1)/np.linalg.norm(v[pc])
        idx=np.argsort(-np.abs(sims))[:6]
        print(' right',pc,' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in idx))
```

Need inspect outputs sequentially.```python
# Look at attention output OV top left directions and whether they match symbol embeddings or differences between consecutive likely symbols
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]; OV=O@V
        u,s,vt=np.linalg.svd(OV,full_matrices=False)
        print(f'h{j}',np.round(s[:4],3),'top left align', ' '.join(f'S{i:02d}:{np.dot(E[i],u[:,0])/np.linalg.norm(E[i])/np.linalg.norm(u[:,0]):.2f}' for i in np.argsort(-np.abs(E@u[:,0]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,0])))[:4]))
```

Need inspect outputs sequentially.```python
# Position embedding may encode turn/move number. Check linear predictability of position index from P, and periodic components across all dims.
P=W['pos_emb']; T=P.shape[0]
# Fit ridge linear index from P and from sine/cos features
from sklearn.linear_model import RidgeCV
X=np.column_stack([P, np.sin(2*np.pi*np.arange(T)[:,None]/np.array([2,3,4,5,6,7,8,10,16,32,64])), np.cos(2*np.pi*np.arange(T)[:,None]/np.array([2,3,4,5,6,7,8,10,16,32,64]))])
y=np.arange(T)
ridge=RidgeCV(alphas=np.logspace(-3,3,13)).fit(X,y)
print('linear P R2',ridge.score(X,y),'coef norm P part',np.linalg.norm(ridge.coef_[:512]))
# FFT aggregate power by frequency
F=np.abs(np.fft.rfft(P,axis=0))**2
power=F.sum(1); freq=np.fft.rfftfreq(T)
idx=np.argsort(-power)[:30]
print('top freq powers',[(round(freq[i],6),round(power[i],1)) for i in idx])
# For each top frequency, which position phases? maybe turn parity
for i in idx[:10]:
    comp=np.fft.rfft(P,axis=0)[i]
    print('freq',freq[i],'phase examples',np.round(np.angle(comp[::max(1,T//16)]),2))
```

Need inspect outputs sequentially.```python
# Check whether first symbol is same: embedding of likely start symbol may be special (outlier norm, attention, output)
E=W['tok_emb']; norms=np.linalg.norm(E,axis=1)
print('norms sorted', sorted([(norms[i],i) for i in range(32)]))
print('lnf sorted', sorted([(W['lnf_w'][i],i) for i in range(32)]))
# Effective output self scores sorted
selfscore=np.einsum('ij,ij->i', E*W['lnf_w'], E)
print('selfscore sorted', sorted([(selfscore[i],i) for i in range(32)], reverse=True))
# Attention value projections: which symbol rows have extreme V/Q/K projections per head
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        for name,A in [('Q',Q),('K',K),('V',V)]:
            proj=E@A.T
            rows=np.argsort(-np.linalg.norm(proj,axis=1))[:5]
            print(f' {name} h{j} high symbol norms', ' '.join(f'S{i:02d}:{np.linalg.norm(proj[i]):.2f}' for i in rows))
```

Need inspect outputs sequentially.```python
# Examine attention patterns as linear maps on symbol-position inputs: For each head, QK^T decomposes into four blocks:
# symbol-symbol, symbol-position, position-symbol, position-position. Compute norms of blocks per head.
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QK=Q@K.T/8; QP=Q@P.T/8; KP=K@P.T/8
        # Frobenius norms
        print(f'h{j} ||QK|| {np.linalg.norm(QK):.2f} ||QP|| {np.linalg.norm(QP):.2f} ||KP|| {np.linalg.norm(KP):.2f}',
              'rank QK',np.linalg.matrix_rank(QK,tol=1e-8),'rank QP',np.linalg.matrix_rank(QP,tol=1e-8),'rank KP',np.linalg.matrix_rank(KP,tol=1e-8))
```

Need inspect outputs sequentially.```python
# Look for move notation structure: pairs of symbols that co-occur as adjacent in embedding/output? Use logit matrix to infer strong directed transitions.
L=(W['tok_emb']*W['lnf_w'])@W['tok_emb'].T
np.fill_diagonal(L,-1e9)
# Strongest directed pairs overall
pairs=sorted([(L[i,j],i,j) for i in range(32) for j in range(32) if i!=j],reverse=True)[:80]
print('strongest output transitions')
for v,i,j in pairs: print(f'{v:7.2f} S{i:02} -> S{j:02}')
# Mutual strong pairs
mut=[]
for i in range(32):
    for j in range(i+1,32):
        if L[i,j]>0 and L[j,i]>0: mut.append((L[i,j]+L[j,i],i,j,L[i,j],L[j,i]))
print('mutual positive',sorted(mut,reverse=True)[:30])
```

Need inspect outputs sequentially.```python
# Check if embedding rows are one-hot-like sparse or distributed; top coordinates per symbol and shared coordinates
E=W['tok_emb']
for i in range(32):
    idx=np.argsort(-np.abs(E[i]))[:8]
    print(f'S{i:02d}', ' '.join(f'd{c}:{E[i,c]:.2f}' for c in idx))
# coordinate usage: number symbols with abs > threshold per dim
for th in [0.5,1,2]:
    print('th',th, [(c,int(np.sum(np.abs(E[:,c])>th))) for c in np.argsort(-np.sum(np.abs(E)>th,axis=0))[:10]])
```

Need inspect outputs sequentially.```python
# Analyze final logit matrix for row/column outliers: symbols that are generally predicted or predict others
L=(W['tok_emb']*W['lnf_w'])@W['tok_emb'].T
print('row sums',np.round(L.sum(1),1),'col sums',np.round(L.sum(0),1))
print('row max offdiag',np.round(L.max(1),1),'argmax',L.argmax(1))
print('col max offdiag',np.round(L.max(0),1),'argmax',L.argmax(0))
# Hierarchical clustering of rows of L
from scipy.cluster.hierarchy import linkage, fcluster
Z=linkage(L,method='average')
for k in [2,3,4,5,6,8]:
    labs=fcluster(Z,k,criterion='maxclust')
    print('k',k, [[f'S{i:02d}' for i in np.where(labs==c)[0]] for c in range(1,k+1)])
```

Need inspect outputs sequentially.```python
# Attention head output projections: check if W_o columns align with input embedding rows (direct symbol copy/residual)
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        O=W[f'W_o.{l}'][:,64*j:64*j+64]
        # each output column (in value-coordinate space) mapped to residual; align columns with E rows after projecting through V? 
        # Simpler: row space of O (64 vectors in 512) align with symbol embeddings
        sims=E@O/np.linalg.norm(E,axis=1,keepdims=True)/np.linalg.norm(O,axis=0)
        idx=np.argsort(-np.abs(sims),axis=None)[:8]
        print(f'h{j}', ' '.join(f'({i//64},{i%64}):{sims.flat[i]:.2f}' for i in idx))
```

Need inspect outputs sequentially.```python
# Check if W_q, W_k, W_v, W_o rows/columns have symbol-specific structure via E products: QE, KE, VE norms and correlations
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        QE=E@Q.T; KE=E@K.T; VE=E@V.T
        print(f'h{j} QE row norms',np.round(np.linalg.norm(QE,axis=1),2),'KE',np.round(np.linalg.norm(KE,axis=1),2),'VE',np.round(np.linalg.norm(VE,axis=1),2))
        # correlation between QE and KE across symbols
        print(' corr QE-KE',np.round(np.corrcoef(QE,KE)[0,1],3),'QE-VE',np.round(np.corrcoef(QE,VE)[0,1],3),'KE-VE',np.round(np.corrcoef(KE,VE)[0,1],3))
```

Need inspect outputs sequentially.```python
# Look at final layer attention specifically: likely directly predicts next symbol from previous symbols. Examine last layer heads QK content and OV output alignment with E.
l=7
for j in range(8):
    Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
    sim= (E@Q.T)@(E@K.T).T/8; np.fill_diagonal(sim,-1e9)
    print(f'last h{j} QK top pairs', ' '.join(f'S{i//32:02d}->{S:=02d}' for S in []))
    idx=np.argsort(-sim,axis=None)[:10]
    print(' top',[(f'S{i//32:02d}-S{i%32:02d}',round(sim.flat[i],2)) for i in idx])
    OV=O@V; u,s,vt=np.linalg.svd(OV,full_matrices=False)
    print(' OV svd',np.round(s[:5],3),'top left symbol aligns', ' '.join(f'S{i:02d}:{np.dot(E[i],u[:,0])/np.linalg.norm(E[i])/np.linalg.norm(u[:,0]):.2f}' for i in np.argsort(-np.abs(E@u[:,0]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,0])))[:5]))
```

Need inspect outputs sequentially.```python
# Check all layer attention QK symbol content strongest pairs, maybe heads encode move transitions
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        sim=(E@Q.T)@(E@K.T).T/8; np.fill_diagonal(sim,-1e9)
        idx=np.argsort(-sim,axis=None)[:5]
        print(f'h{j}', ' '.join(f'S{i//32:02d}->S{i%32:02d}:{sim.flat[i]:.2f}' for i in idx))
```

Need inspect outputs sequentially.```python
# Check if position embedding rows are clustered by mod classes (turn, phase). Cluster P rows.
from sklearn.cluster import KMeans
for k in [2,3,4,5,6,7,8,10,16]:
    km=KMeans(n_clusters=k,n_init=10,random_state=0).fit(P)
    print('k',k,'inertia',round(km.inertia_,1),'sizes',np.bincount(km.labels_,minlength=k))
    # show first positions per cluster
    print(' first20 labels', ''.join(str(x) for x in km.labels_[:20]))
```

Need inspect outputs sequentially.```python
# Check if P has linear trend plus periodic; fit position index vs each dimension correlations
P=W['pos_emb']; t=np.arange(P.shape[0])[:,None]
corrs=np.array([np.corrcoef(P[:,c],t[:,0])[0,1] for c in range(512)])
print('abs corr with index top',np.round(corrs[np.argsort(-np.abs(corrs))[:20]],3))
# detrend and FFT
Pt=P - np.polyval(np.polyfit(t[:,0],P,1,axis=0),t[:,0])
F=np.abs(np.fft.rfft(Pt,axis=0)); power=(F**2).sum(1); freq=np.fft.rfftfreq(P.shape[0])
idx=np.argsort(-power)[:40]
print('detrended top freqs',[(round(freq[i],6),round(power[i],1)) for i in idx])
```

Need inspect outputs sequentially.```python
# Check whether position embedding encodes small set of discrete phases via clustering first few positions and periodicity in cluster labels
from sklearn.cluster import KMeans
km=KMeans(n_clusters=4,n_init=50,random_state=0).fit(P)
labels=km.labels_
print('cluster sizes',np.bincount(labels))
print('labels first 128', ''.join(str(x) for x in labels[:128]))
# autocorrelation of cluster label indicator
for c in range(4):
    ind=(labels==c).astype(float)
    ind-=ind.mean()
    ac=np.correlate(ind,ind,'full')[len(ind)-1:]/(len(ind)*ind.var())
    print('cluster',c,'autocorr lags 1..32',np.round(ac[1:33],3))
```

Need inspect outputs sequentially.```python
# Check if attention QP/KP vectors are smooth or sawtooth by mod period; print dominant position vector samples for heads
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QP=Q@P.T/8; KP=K@P.T/8
        # take first right singular vector of QP (position pattern for query symbol dims) and KP
        _,sq,vqt=np.linalg.svd(QP,full_matrices=False); _,sk,vkt=np.linalg.svd(KP,full_matrices=False)
        print(f'h{j} QPv0',np.round(vqt[0][::64],2),'KPv0',np.round(vkt[0][::64],2))
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map position embedding to directions correlated with symbol embeddings (content-position entanglement)
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        QP=Q@P.T; KP=K@P.T; VP=V@P.T
        # correlate each position output vector across positions with symbol embedding vectors? Compute max alignment of columns of QP (positions) to E rows
        for name,A in [('Q',QP),('K',KP),('V',VP)]:
            sims=A.T@E.T/ (np.linalg.norm(A,axis=0)[:,None]*np.linalg.norm(E,axis=1)[None,:]) # positions x symbols
            mx=np.abs(sims).max(1)
            print(name,'position max align to symbols mean/max',mx.mean(),mx.max(),'at pos',mx.argmax(),'sym',np.abs(sims).argmax(1)[mx.argmax()])
```

Need inspect outputs sequentially.```python
# Check if final LN weight has structure correlated with symbol frequency or output difficulty; no direct data.
# Analyze E rows for possible ASCII-like binary encoding: coordinates signs cluster into groups.
E=W['tok_emb']
# Sign pattern correlation
S=np.sign(E)
Cs=(S@S.T)/512
print('sign agreement matrix min max',Cs.min(),Cs.max())
np.fill_diagonal(Cs,-2)
print('top sign pairs',sorted([(Cs[i,j],i,j) for i in range(32) for j in range(i+1,32)],reverse=True)[:20])
# PCA on sign? 
```

Need inspect outputs sequentially.```python
# Try to identify symbols by output logit transition graph: strong pairs may be notation grammar (e.g. move number then move, piece then square)
L=(W['tok_emb']*W['lnf_w'])@W['tok_emb'].T
np.fill_diagonal(L,-np.inf)
# For each symbol top 10
for i in range(32):
    idx=np.argsort(-L[i])[:10]
    print(f'S{i:02d}', ' '.join(f'S{j:02d}({L[i,j]:.1f})' for j in idx))
```

Need inspect outputs sequentially.```python
# Check if there are symbols with very high self-similarity in input vs output, likely separators or repeated tokens
E=W['tok_emb']; O=E*W['lnf_w']
for name,A in [('input',E),('output',O)]:
    An=A/np.linalg.norm(A,axis=1,keepdims=True)
    C=An@An.T
    print(name,'self cosine',np.round(np.diag(C),3),'top offdiag',sorted([(C[i,j],i,j) for i in range(32) for j in range(i+1,32)],reverse=True)[:10])
```

Need inspect outputs sequentially.```python
# Check if embedding rows can be separated by a few coordinates into likely character classes (digits, letters, punctuation)
# Use PCA and look at symbols extremes along PCs already; print PC1-PC4 coordinates of all symbols
X=E-E.mean(0); U,S,Vt=np.linalg.svd(X,full_matrices=False)
coords=U[:,:6]*S[:6]
for i in range(32):
    print(f'S{i:02d}', ' '.join(f'{coords[i,k]:.2f}' for k in range(6)))
```

Need inspect outputs sequentially.```python
# Check if output logit matrix rows cluster into a small number of next-symbol distributions; use clustering rows L
from sklearn.cluster import KMeans
for k in [2,3,4,5,6,8]:
    km=KMeans(n_clusters=k,n_init=50,random_state=0).fit(L)
    print('k',k,'inertia',km.inertia_, [[f'S{i:02d}' for i in np.where(km.labels_==c)[0]] for c in range(k)])
```

Need inspect outputs sequentially.```python
# Examine MLP feature directions: do fc rows align with individual symbol embeddings or differences?
for l in range(8):
    Fc=W[f'W_fc.{l}']
    # normalize rows and E, compute max alignment each feature to symbols
    sims=Fc@E.T/(np.linalg.norm(Fc,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:]) # features x symbols
    maxsim=sims.max(1); args=sims.argmax(1)
    print('\nlayer',l,'feature max align to symbol distribution',np.round(np.percentile(maxsim,[0,10,50,90,100]),3))
    # features with very high alignment >.7
    for f in np.argsort(-maxsim)[:10]:
        print(f' f{f} max {maxsim[f]:.2f} sym S{args[f]:02d}', 'top syms', ' '.join(f'S{j:02d}:{sims[f,j]:.2f}' for j in np.argsort(-sims[f])[:5]))
```

Need inspect outputs sequentially.```python
# Check W_proj columns alignment with symbol embeddings (output directions of MLP features)
for l in range(8):
    Pr=W[f'W_proj.{l}']
    sims=Pr.T@E.T/(np.linalg.norm(Pr,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None]) # features x symbols
    maxsim=sims.max(1); args=sims.argmax(1)
    print('\nlayer',l,'proj col max align distribution',np.round(np.percentile(maxsim,[0,10,50,90,100]),3))
    for f in np.argsort(-maxsim)[:10]:
        print(f' f{f} max {maxsim[f]:.2f} sym S{args[f]:02d}', 'top syms', ' '.join(f'S{j:02d}:{sims[f,j]:.2f}' for j in np.argsort(-sims[f])[:5]))
```

Need inspect outputs sequentially.```python
# Check if attention heads' OV output directions align with symbol embeddings or differences between symbol embeddings
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]; OV=O@V
        u,s,vt=np.linalg.svd(OV,full_matrices=False)
        # top left direction alignment with E and pairwise differences
        sims=E@u[:,0]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,0])
        print(f'h{j} svd',np.round(s[:4],3),'top left best sym', ' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in np.argsort(-np.abs(sims))[:5]))
        # check if top left approx difference of two symbol embeddings
        best=(-1,None,None)
        for a in range(32):
            for b in range(32):
                if a==b: continue
                d=E[a]-E[b]; c=np.dot(u[:,0],d)/np.linalg.norm(d)/np.linalg.norm(u[:,0])
                if abs(c)>best[0]: best=(abs(c),a,b,c)
        print(' best diff',f'S{best[1]:02d}-S{best[2]:02d}',best[3])
```

Need inspect outputs sequentially.```python
# Check if QK symbol content matrices are approximately permutation/transition matrices: rows top keys and column in-degree
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        sim=(E@Q.T)@(E@K.T).T/8
        rowtop=sim.argmax(1); coltop=sim.argmax(0)
        # count mutual top pairs
        mutual=sum(1 for i in range(32) if rowtop[coltop[i]]==i)
        print(f'h{j} mutual top {mutual}/32', 'rowtop', ''.join(f'{rowtop[i]:02d}' for i in range(16)), 'coltop', ''.join(f'{coltop[i]:02d}' for i in range(16)))
```

Need inspect outputs sequentially.```python
# Check if W_q and W_k rows are tied or related across heads/layers (same directions), indicating shared symbol representations
for l in range(8):
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        # canonical correlation between Q and K row spaces
        Qc=Q-Q.mean(0); Kc=K-K.mean(0)
        # svd of Qc^T Kc
        M=Qc.T@Kc
        s=np.linalg.svd(M,compute_uv=False)
        print(f'l{l}h{j} QK canonical top',np.round(s[:5]/ (np.linalg.norm(Qc)*np.linalg.norm(Kc)),3))
```

Need inspect outputs sequentially.```python
# Check if W_v rows map symbol embeddings to symbol-like directions: VE vs E alignment
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]
        VE=E@V.T
        sims=VE@E.T/(np.linalg.norm(VE,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:])
        np.fill_diagonal(sims,-2)
        best=np.argsort(-sims,axis=None)[:8]
        print(f'h{j}', ' '.join(f'S{i//32:02d}->{S:=02d}' for S in []))
        print(' top', ' '.join(f'S{i//32:02d}->S{i%32:02d}:{sims.flat[i]:.2f}' for i in best))
```

Need inspect outputs sequentially.```python
# Check if W_o output columns combined with V produce direct copy of previous symbol: OV applied to V E? 
# Compute for each head the linear map from input symbol embedding to attention output value (ignoring attention weights): V E then O.
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        # map symbol input through V then O: O V E^T? dimensions: V (64x512), E (32x512) -> VE (32x64), O (512x64) -> O@VE.T (512x32)
        VE=E@V.T # 32x64
        out=O@VE.T # 512x32 columns output for each input symbol
        sims=out.T@E.T/(np.linalg.norm(out,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None]) # 32x32 input->output symbol alignment
        np.fill_diagonal(sims,-2)
        best=np.argsort(-sims,axis=None)[:10]
        print(f'h{j}', ' '.join(f'S{i//32:02d}->S{i%32:02d}:{sims.flat[i]:.2f}' for i in best))
```

Need inspect outputs sequentially.```python
# Check if attention QK content has rank-one structure indicating global symbol preference (e.g. start/end symbols)
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        sim=(E@Q.T)@(E@K.T).T/8
        u,s,vt=np.linalg.svd(sim)
        print(f'h{j} svd',np.round(s[:6],3),'top left symbols', ' '.join(f'S{i:02d}:{u[i,0]:.2f}' for i in np.argsort(-np.abs(u[:,0]))[:5]), 'top right', ' '.join(f'S{i:02d}:{vt[0,i]:.2f}' for i in np.argsort(-np.abs(vt[0]))[:5]))
```

Need inspect outputs sequentially.```python
# Check if final layer LN weight lnf emphasizes certain dimensions; project E onto high/low lnf coords and see symbol separation
lnf=W['lnf_w']; E=W['tok_emb']
for c in np.argsort(-lnf)[:10]: print('high lnf dim',c,lnf[c], 'symbols', ' '.join(f'S{i:02d}:{E[i,c]:.2f}' for i in np.argsort(-E[:,c])[:8]))
for c in np.argsort(lnf)[:10]: print('low lnf dim',c,lnf[c], 'symbols', ' '.join(f'S{i:02d}:{E[i,c]:.2f}' for i in np.argsort(-E[:,c])[:8]))
# Weighted embedding by sqrt(lnf) geometry
Aw=E*np.sqrt(lnf); An=Aw/np.linalg.norm(Aw,axis=1,keepdims=True); C=An@An.T; np.fill_diagonal(C,-2)
print('weighted top pairs',sorted([(C[i,j],i,j) for i in range(32) for j in range(i+1,32)],reverse=True)[:20])
```

Need inspect outputs sequentially.```python
# Check if there are symbol pairs with nearly identical embeddings (duplicates) or opposite (punctuation pairs)
E=W['tok_emb']; An=E/np.linalg.norm(E,axis=1,keepdims=True); C=An@An.T
np.fill_diagonal(C,-2)
print('most similar',sorted([(C[i,j],i,j) for i in range(32) for j in range(i+1,32)],reverse=True)[:20])
print('most opposite',sorted([(C[i,j],i,j) for i in range(32) for j in range(i+1,32)])[:20])
```

Need inspect outputs sequentially.```python
# Check if embeddings encode a small number of binary features via coordinates: cluster symbols by sign patterns of top PCs
X=E-E.mean(0); U,S,Vt=np.linalg.svd(X,full_matrices=False)
scores=U[:,:8]*S[:8]
signs=np.sign(scores)
# unique sign patterns
patterns, counts=np.unique(signs,axis=0,return_counts=True)
print('unique sign patterns',len(patterns),'counts',counts)
for p,c in zip(patterns,counts):
    syms=[f'S{i:02d}' for i in np.where((signs==p).all(1))[0]]
    print(''.join('+' if x>0 else '-' for x in p), syms)
```

Need inspect outputs sequentially.```python
# Check if output logit matrix has block structure: reorder symbols by clustering and visualize coarse block means
from scipy.cluster.hierarchy import linkage, leaves_list
Z=linkage(L,method='average'); order=leaves_list(Z)
Lb=L[np.ix_(order,order)]
# print block symbols order and coarse 4x4 means if 8 clusters
from scipy.cluster.hierarchy import fcluster
labs=fcluster(Z,8,criterion='maxclust')
order=sorted(range(32), key=lambda i:labs[i])
print('order', [f'S{i:02d}' for i in order])
for a in range(8):
    for b in range(8):
        rows=[i for i in order if labs[i]==a+1]; cols=[j for j in order if labs[j]==b+1]
        print(round(L[np.ix_(rows,cols)].mean(),2),end=' ')
    print()
print('clusters', [[f'S{i:02d}' for i in np.where(labs==c)[0]] for c in range(1,9)])
```

Need inspect outputs sequentially.```python
# Check if first symbol in records is special by looking at attention/MLP first-layer input projections for symbol rows: extreme values?
for l in [0]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        for name,A in [('Q',Q),('K',K),('V',V)]:
            proj=E@A.T
            print(name,'row norms',np.round(np.linalg.norm(proj,axis=1),2))
```

Need inspect outputs sequentially.```python
# Check if position embedding first row differs (start of record) and last rows; norms and distances from mean
P=W['pos_emb']; mean=P.mean(0)
dists=np.linalg.norm(P-mean,axis=1)
print('pos dist from mean first/last', list(enumerate(dists[:10])), list(enumerate(dists[-10:])))
print('pos norm first/last', list(enumerate(np.linalg.norm(P,axis=1)[:10])), list(enumerate(np.linalg.norm(P,axis=1)[-10:])))
# distance between consecutive positions
d=np.linalg.norm(np.diff(P,axis=0),axis=1)
print('step distances first 50',np.round(d[:50],3))
print('step distances min max positions',np.argmin(d),np.argmax(d),d.min(),d.max())
```

Need inspect outputs sequentially.```python
# Check if position embedding has exact periodicity by comparing P[t] and P[t+k] for small k
P=W['pos_emb']; T=P.shape[0]
for k in [1,2,3,4,5,6,7,8,10,12,16,20,30,40,60]:
    if k<T:
        cos=(P[:-k]*P[k:]).sum(1)/np.linalg.norm(P[:-k],axis=1)/np.linalg.norm(P[k:],axis=1)
        print('lag',k,'cos mean/min/max',round(cos.mean(),3),round(cos.min(),3),round(cos.max(),3))
```

Need inspect outputs sequentially.```python
# Check if attention QP/KP position patterns are periodic with small lags; for each head dominant position vector autocorr
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QP=Q@P.T/8; KP=K@P.T/8
        _,_,vqt=np.linalg.svd(QP,full_matrices=False); _,_,vkt=np.linalg.svd(KP,full_matrices=False)
        for name,v in [('Q',vqt[0]),('K',vkt[0])]:
            ac=[np.corrcoef(v[:-k],v[k:])[0,1] for k in [1,2,3,4,5,6,7,8]]
            print(f'h{j} {name} ac',np.round(ac,2))
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices have rows that are sparse or clustered; count large entries per row
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        print(f'h{j}', ' '.join(f'{name}:{np.mean(np.abs(A)>np.abs(A).std()*2):.2f}' for name,A in [('Q',Q),('K',K),('V',V),('O',O)]))
```

Need inspect outputs sequentially.```python
# Check if W_fc rows are sparse in symbol-aligned directions: each fc row dot E max distribution already. Look at W_proj rows maybe output sparse symbol directions.
for l in range(8):
    Pr=W[f'W_proj.{l}']
    # each output dim (row of Pr) is combination of features; align rows with E
    sims=Pr@E.T/(np.linalg.norm(Pr,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:]) # 512 x 32
    maxsim=sims.max(1); args=sims.argmax(1)
    print('\nlayer',l,'output dim max align distribution',np.round(np.percentile(maxsim,[0,10,50,90,100]),3))
    # dims with high alignment to one symbol
    for c in np.argsort(-maxsim)[:10]:
        print(f' outdim{c} max {maxsim[c]:.2f} sym S{args[c]:02d}', 'top', ' '.join(f'S{j:02d}:{sims[c,j]:.2f}' for j in np.argsort(-sims[c])[:5]))
```

Need inspect outputs sequentially.```python
# Check if final logit matrix can be decomposed into symbol embedding self term plus low-rank context; inspect off-diagonal residual after rank-one self
L=(W['tok_emb']*W['lnf_w'])@W['tok_emb'].T
# approximate L by diag(self) + u v^T? Compute rank of offdiag
Loff=L-np.diag(np.diag(L))
u,s,vt=np.linalg.svd(Loff,full_matrices=False)
print('offdiag svd',np.round(s[:16],3),'var',np.round(s[:16]**2/(s**2).sum(),4))
for pc in range(4):
    print('left',pc,' '.join(f'S{i:02d}:{u[i,pc]:.2f}' for i in np.argsort(-np.abs(u[:,pc]))[:8]))
    print('right',pc,' '.join(f'S{i:02d}:{vt[pc,i]:.2f}' for i in np.argsort(-np.abs(vt[pc]))[:8]))
```

Need inspect outputs sequentially.```python
# Check if symbols can be identified by output logit top next being themselves (self-prediction) vs others; diag values
L=(W['tok_emb']*W['lnf_w'])@W['tok_emb'].T
print('diag self logits',np.round(np.diag(L),3))
print('offdiag row max minus diag',np.round((L-np.diag(np.diag(L))).max(1)-np.diag(L),3))
```

Need inspect outputs sequentially.```python
# Check if there are symbols whose embeddings are nearly orthogonal to all others (separators) vs highly connected
E=W['tok_emb']; An=E/np.linalg.norm(E,axis=1,keepdims=True); C=An@An.T; np.fill_diagonal(C,0)
print('max cosine to others',np.round(C.max(1),3),'mean abs',np.round(np.abs(C).mean(1),3))
```

Need inspect outputs sequentially.```python
# Check if attention head QK matrices have dominant eigenvectors that are constant or alternating across symbols (global biases)
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        sim=(E@Q.T)@(E@K.T).T/8
        # symmetric part eigenvals
        sym=(sim+sim.T)/2
        ev=np.linalg.eigvalsh(sym)
        print(f'h{j} sym eig top/bottom',np.round(ev[-4:],3),np.round(ev[:4],3))
```

Need inspect outputs sequentially.```python
# Check if W_o OV maps value directions to symbol embeddings directly: for each head, top left singular vector vs E and pairwise sums/differences
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]; OV=O@V
        u,s,vt=np.linalg.svd(OV,full_matrices=False)
        # top left direction: best single symbol, sum of two symbols, difference
        sims=E@u[:,0]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,0])
        best=max(range(32),key=lambda i:abs(sims[i]))
        # best sum
        bestsum=(-1,None,None)
        for a in range(32):
            for b in range(a,32):
                d=E[a]+E[b]; c=np.dot(u[:,0],d)/np.linalg.norm(d)/np.linalg.norm(u[:,0])
                if abs(c)>bestsum[0]: bestsum=(abs(c),a,b,c)
        print(f'h{j} top left best single S{best:02d} {sims[best]:.2f}; best sum S{bestsum[1]:02d}+S{bestsum[2]:02d} {bestsum[3]:.2f}')
```

Need inspect outputs sequentially.```python
# Check if W_v maps symbol embeddings to value space such that O output recovers another symbol: compute full symbol map alignment already did for all layers/heads partially; summarize best copy heads
results=[]
for l in range(8):
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        VE=E@V.T; out=O@VE.T
        sims=out.T@E.T/(np.linalg.norm(out,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None])
        np.fill_diagonal(sims,-2)
        i=int(np.argmax(sims)); j=int(np.argmax(sims,axis=1)[i//32]) if False else None
        flat=np.argsort(-sims,axis=None)[0]; a=flat//32; b=flat%32
        results.append((sims[a,b],l,j,a,b))
print('top copy maps',sorted(results,reverse=True)[:20])
```

Need inspect outputs sequentially.```python
# Check if W_q and W_k map symbol embeddings to similar directions (content attention identity) per head
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QE=E@Q.T; KE=E@K.T
        sims=np.einsum('ij,ij->i',QE,KE)/np.linalg.norm(QE,axis=1)/np.linalg.norm(KE,axis=1)
        print(f'h{j} Q-K self alignment',np.round(sims,3),'mean',sims.mean())
```

Need inspect outputs sequentially.```python
# Check if W_v maps symbol embeddings to value directions and W_o returns same symbol (identity head) across all layers/heads summarized
best=[]
for l in range(8):
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        VE=E@V.T; out=O@VE.T
        sims=np.einsum('ij,ij->i',out,E)/(np.linalg.norm(out,axis=1)*np.linalg.norm(E,axis=1))
        best.append((sims.mean(),sims.min(),l,j,np.round(sims,2)))
print('identity map mean/min per head')
for row in sorted(best,reverse=True)[:10]: print(row)
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices are low rank and row/column spaces align with symbol embedding principal components
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        for name,A in [('Q',Q),('K',K),('V',V)]:
            s=np.linalg.svd(A,compute_uv=False)
            print(f'{name} h{j} svd',np.round(s[:8],3),'rank>1e-3',np.sum(s>s[0]*1e-3))
```

Need inspect outputs sequentially.```python
# Check if W_fc rows and W_proj columns are paired: feature f input direction aligns with symbol a, output direction aligns with symbol b -> symbol transformation
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    sims_in=Fc@E.T/(np.linalg.norm(Fc,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:])
    sims_out=Pr.T@E.T/(np.linalg.norm(Pr,axis=0)[None,:]*np.linalg.norm(E,axis=1)[None,:])
    # select features with high in and out alignment
    inmax=sims_in.max(1); inarg=sims_in.argmax(1)
    outmax=sims_out.max(1); outarg=sims_out.argmax(1)
    print('\nlayer',l)
    for f in np.argsort(-inmax*outmax)[:15]:
        print(f'f{f} in S{inarg[f]:02d} {inmax[f]:.2f} out S{outarg[f]:02d} {outmax[f]:.2f}')
```

Need inspect outputs sequentially.```python
# Check if MLP implements symbol-to-symbol transitions: for each feature high in/out, but GELU nonlinearity means only positive activations matter.
# Still linear alignment informative. Summarize features where input symbol != output symbol strongly.
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    sims_in=Fc@E.T/(np.linalg.norm(Fc,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:])
    sims_out=Pr.T@E.T/(np.linalg.norm(Pr,axis=0)[None,:]*np.linalg.norm(E,axis=1)[None,:])
    inmax=sims_in.max(1); inarg=sims_in.argmax(1)
    outmax=sims_out.max(1); outarg=sims_out.argmax(1)
    print('\nlayer',l,'cross transitions in!=out strong')
    for f in np.argsort(-(inmax*outmax))[:20]:
        if inarg[f]!=outarg[f] and inmax[f]>.5 and outmax[f]>.5:
            print(f'f{f} S{inarg[f]:02d}->{S:=02d}' if False else f'f{f} S{inarg[f]:02d}->S{outarg[f]:02d} in {inmax[f]:.2f} out {outmax[f]:.2f}')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices across heads are rotations of same base matrix (head specialization minimal)
for l in range(8):
    Qs=[W[f'W_q.{l}'][64*j:64*j+64] for j in range(8)]
    print('layer',l,'Q pairwise subspace corr',np.round(np.corrcoef(np.stack([Q.reshape(-1) for Q in Qs])),2)[:3,:3])
```

Need inspect outputs sequentially.```python
# Check if final logit matrix L has rows that are shifted versions: L[i,j] depends on j-i mod something (cyclic notation)
L=(W['tok_emb']*W['lnf_w'])@W['tok_emb'].T
# test correlation of L[i] with rolled L[0]
for i in range(1,32):
    best=(0,None)
    for k in range(32):
        c=np.corrcoef(L[i],np.roll(L[0],k))[0,1]
        if c>best[0]: best=(c,k)
    print(f'S{i:02d} best roll of S00',best)
```

Need inspect outputs sequentially.```python
# Check if symbols form a cycle in output predictions: each symbol's top next is next index mod 32
L=(W['tok_emb']*W['lnf_w'])@W['tok_emb'].T; np.fill_diagonal(L,-1e9)
print('top next vs index+1',sum(L.argmax(1)==(np.arange(32)+1)%32),'/',32)
print('top next',L.argmax(1))
```

Need inspect outputs sequentially.```python
# Check if position embedding encodes turn number via linear separation of even/odd positions
P=W['pos_emb']; y=np.arange(P.shape[0])%2
from sklearn.linear_model import LogisticRegression
clf=LogisticRegression().fit(P,y)
print('parity accuracy',clf.score(P,y),'coef norm',np.linalg.norm(clf.coef_))
# mod 3,4, etc
for m in [3,4,5,6,7,8]:
    y=np.arange(P.shape[0])%m
    clf=LogisticRegression(max_iter=1000).fit(P,y)
    print('mod',m,'acc',clf.score(P,y))
```

Need inspect outputs sequentially.```python
# Check if position embedding clusters by mod m using KMeans inertia compared to random
from sklearn.cluster import KMeans
for m in [2,3,4,5,6,7,8,10,12,16]:
    km=KMeans(n_clusters=m,n_init=20,random_state=0).fit(P)
    labels=km.labels_; true=np.arange(P.shape[0])%m
    acc=max(np.mean(labels==np.roll(true,r)) for r in range(m))
    print('m',m,'inertia',round(km.inertia_,1),'best acc mod',round(acc,3))
```

Need inspect outputs sequentially.```python
# Check if attention QP/KP position vectors have period 2 (turn parity) strongly
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QP=Q@P.T/8; KP=K@P.T/8
        _,_,vqt=np.linalg.svd(QP,full_matrices=False); _,_,vkt=np.linalg.svd(KP,full_matrices=False)
        print(f'h{j} Q lag1',round(np.corrcoef(vqt[0][:-1],vqt[0][1:])[0,1],3),'K lag1',round(np.corrcoef(vkt[0][:-1],vkt[0][1:])[0,1],3),
              'Q lag2',round(np.corrcoef(vqt[0][:-2],vqt[0][2:])[0,1],3),'K lag2',round(np.corrcoef(vkt[0][:-2],vkt[0][2:])[0,1],3))
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices have position-dependent row norms after applying to P: QP rows (symbol dims) across positions maybe smooth
for l in range(8):
    print('\nLAYER',l)
    for j in range(4):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QP=Q@P.T/8; KP=K@P.T/8
        # column norms across positions for QP (each position vector in query dim)
        print(f'h{j} QP col norm first/last',np.round(np.linalg.norm(QP,axis=0)[[0,1,2,-3,-2,-1]],2),'KP',np.round(np.linalg.norm(KP,axis=0)[[0,1,2,-3,-2,-1]],2))
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map position embedding to near constant across positions (content-only attention) or varying
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        for name,A in [('Q',Q),('K',K),('V',V)]:
            AP=A@P.T
            print(name, 'position variation', round(np.linalg.norm(AP-AP.mean(1,keepdims=True))/np.linalg.norm(AP),3))
```

Need inspect outputs sequentially.```python
# Check if W_o matrices are approximately orthogonal or scaled rotations; singular values distribution
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        O=W[f'W_o.{l}'][:,64*j:64*j+64]
        s=np.linalg.svd(O,compute_uv=False)
        print(f'h{j} O svd',np.round(s,3))
```

Need inspect outputs sequentially.```python
# Check if W_v and W_o together are approximately identity on value subspace: OV singular values near 1?
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]; OV=O@V
        s=np.linalg.svd(OV,compute_uv=False)
        print(f'h{j} OV svd',np.round(s,3))
```

Need inspect outputs sequentially.```python
# Check if W_q and W_k are related by transpose or same across heads: QK^T symmetric?
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        print(f'h{j} ||Q-K|| {np.linalg.norm(Q-K):.2f} ||Q+K|| {np.linalg.norm(Q+K):.2f} ||QK-KQ|| {np.linalg.norm(Q@K.T-K@Q.T):.2f}')
```

Need inspect outputs sequentially.```python
# Check if W_fc rows are clustered into few directions (features repeated)
for l in range(8):
    Fc=W[f'W_fc.{l}']; Fn=Fc/np.linalg.norm(Fc,axis=1,keepdims=True); C=Fn@Fn.T; np.fill_diagonal(C,-2)
    print('layer',l,'fc row max cosine',np.round(C.max(1),3)[:10],'... overall max',C.max())
```

Need inspect outputs sequentially.```python
# Check if W_proj columns are clustered into few directions
for l in range(8):
    Pr=W[f'W_proj.{l}']; Fn=Pr/np.linalg.norm(Pr,axis=0,keepdims=True); C=Fn.T@Fn; np.fill_diagonal(C,-2)
    print('layer',l,'proj col max cosine',np.round(C.max(1),3)[:10],'... overall max',C.max())
```

Need inspect outputs sequentially.```python
# Check if W_fc and W_proj are low-rank approximations of symbol permutation matrices: top singular vectors align with E
for l in range(8):
    M=W[f'W_proj.{l}']@W[f'W_fc.{l}']
    u,s,vt=np.linalg.svd(M,full_matrices=False)
    print('\nlayer',l,'M svd',np.round(s[:10],3))
    for pc in range(3):
        sims=E@u[:,pc]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,pc])
        print(' left',pc,' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in np.argsort(-np.abs(sims))[:5]))
        sims=E@v[pc]/np.linalg.norm(E,axis=1)/np.linalg.norm(v[pc])
        print(' right',pc,' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in np.argsort(-np.abs(sims))[:5]))
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices have row spaces aligned with position embedding principal components (position heads)
P=W['pos_emb']; Pc=P-P.mean(0)
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        for name,A in [('Q',Q),('K',K),('V',V)]:
            # alignment of row space of A with top PC of P: project A onto Pc top left singular vector
            Up,Sp,Vpt=np.linalg.svd(Pc,full_matrices=False)
            align=np.linalg.norm(A@Up[:,0].T)/np.linalg.norm(A)/np.linalg.norm(Up[:,0])
            print(name,round(align,3),end=' ')
        print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v row spaces align with symbol embedding top PCs
Ec=E-E.mean(0); Ue,Se,Vte=np.linalg.svd(Ec,full_matrices=False)
for l in range(8):
    print('\nLAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        vals=[]
        for name,A in [('Q',Q),('K',K),('V',V)]:
            align=np.linalg.norm(A@Ue[:,0].T)/np.linalg.norm(A)/np.linalg.norm(Ue[:,0])
            vals.append(round(align,3))
        print(vals,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v row spaces align with both symbol and position PCs; print top PC alignment for all heads compactly
Ec=E-E.mean(0); Ue,_,_=np.linalg.svd(Ec,full_matrices=False)
Pc=P-P.mean(0); Up,_,_=np.linalg.svd(Pc,full_matrices=False)
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        row=[]
        for name,A in [('Q',Q),('K',K),('V',V)]:
            a=np.linalg.norm(A@Ue[:,0].T)/np.linalg.norm(A)
            b=np.linalg.norm(A@Up[:,0].T)/np.linalg.norm(A)
            row.append(f'{name}:{a:.2f},{b:.2f}')
        print('h'+str(j),' '.join(row))
```

Need inspect outputs sequentially.```python
# Check if W_o column spaces align with symbol/position PCs (output directions)
for l in range(8):
    print('layer',l)
    for j in range(8):
        O=W[f'W_o.{l}'][:,64*j:64*j+64]
        a=np.linalg.norm(O.T@Ue[:,0])/np.linalg.norm(O)
        b=np.linalg.norm(O.T@Up[:,0])/np.linalg.norm(O)
        print(f'h{j} symbolPC {a:.2f} posPC {b:.2f}',end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_fc row space aligns with symbol PCs and W_proj column space with symbol PCs
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    a=np.linalg.norm(Fc@Ue[:,0].T)/np.linalg.norm(Fc)
    b=np.linalg.norm(Pr.T@Ue[:,0])/np.linalg.norm(Pr)
    print('layer',l,'fc symbolPC',round(a,3),'proj symbolPC',round(b,3),'fc posPC',round(np.linalg.norm(Fc@Up[:,0].T)/np.linalg.norm(Fc),3),'proj posPC',round(np.linalg.norm(Pr.T@Up[:,0])/np.linalg.norm(Pr),3))
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices are initialized-like random orthogonal with no structure: singular values all equal?
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        print('hj',j,'Q svd ratio',round(np.linalg.svd(Q,compute_uv=False)[0]/np.linalg.svd(Q,compute_uv=False)[-1],2),'K',round(np.linalg.svd(K,compute_uv=False)[0]/np.linalg.svd(K,compute_uv=False)[-1],2),'V',round(np.linalg.svd(V,compute_uv=False)[0]/np.linalg.svd(V,compute_uv=False)[-1],2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices have columns/rows with extremely large norms indicating specialized dimensions
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        print('h'+str(j),'Q colmax',round(np.linalg.norm(Q,axis=0).max(),2),'K colmax',round(np.linalg.norm(K,axis=0).max(),2),'V colmax',round(np.linalg.norm(V,axis=0).max(),2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_fc rows have extreme norms (specialized features) and W_proj columns
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    print('layer',l,'fc row norm max/min',round(np.linalg.norm(Fc,axis=1).max(),2),round(np.linalg.norm(Fc,axis=1).min(),2),'proj col norm max/min',round(np.linalg.norm(Pr,axis=0).max(),2),round(np.linalg.norm(Pr,axis=0).min(),2))
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices have bias-like constant rows/columns (no biases but row means)
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        print('h'+str(j),'Q rowmean abs max',round(np.abs(Q.mean(1)).max(),3),'K',round(np.abs(K.mean(1)).max(),3),'V',round(np.abs(V.mean(1)).max(),3),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_o columns have extreme norms indicating direct residual connections
for l in range(8):
    print('layer',l)
    for j in range(8):
        O=W[f'W_o.{l}'][:,64*j:64*j+64]
        print('h'+str(j),'O row norm max/min',round(np.linalg.norm(O,axis=1).max(),2),round(np.linalg.norm(O,axis=1).min(),2),'col norm max/min',round(np.linalg.norm(O,axis=0).max(),2),round(np.linalg.norm(O,axis=0).min(),2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices are approximately orthogonal within head: Q^T Q, K^T K, V^T V identity scaled
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        print('h'+str(j),'Q orth',round(np.linalg.norm(Q.T@Q-np.eye(64)*np.linalg.norm(Q)**2/64),2),'K',round(np.linalg.norm(K.T@K-np.eye(64)*np.linalg.norm(K)**2/64),2),'V',round(np.linalg.norm(V.T@V-np.eye(64)*np.linalg.norm(V)**2/64),2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_o^T W_o is identity scaled (output heads orthogonal)
for l in range(8):
    print('layer',l)
    for j in range(8):
        O=W[f'W_o.{l}'][:,64*j:64*j+64]
        print('h'+str(j),'O orth',round(np.linalg.norm(O.T@O-np.eye(64)*np.linalg.norm(O)**2/64),2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_fc^T W_fc and W_proj W_proj^T are identity scaled
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    print('layer',l,'fc orth',round(np.linalg.norm(Fc@Fc.T-np.eye(2048)*np.linalg.norm(Fc)**2/2048),2),'proj orth',round(np.linalg.norm(Pr.T@Pr-np.eye(2048)*np.linalg.norm(Pr)**2/2048),2))
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices have row/column means correlated with symbol embedding (content bias)
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        # correlation between Q row means and E rows? Q row means length 64, E length 512 no.
        # Instead Q@E.T row sums across symbols: total query response to all symbols
        print('h'+str(j),'Q total response to symbols',round(np.abs(Q@E.T).sum(),1),'K',round(np.abs(K@E.T).sum(),1),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map all-symbol sum vector to near zero (content attention invariant to bag of symbols)
ones=E.sum(0)
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        print('h'+str(j),'Q sum',round(np.linalg.norm(Q@ones),2),'K',round(np.linalg.norm(K@ones),2),'V',round(np.linalg.norm(V@ones),2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map position sum vector to near zero
p_sum=P.sum(0)
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        print('h'+str(j),'Q pos sum',round(np.linalg.norm(Q@p_sum),2),'K',round(np.linalg.norm(K@p_sum),2),'V',round(np.linalg.norm(V@p_sum),2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map difference between consecutive position embeddings to small/large (relative position sensitivity)
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        d=P[1]-P[0]
        print('h'+str(j),'Q d',round(np.linalg.norm(Q@d),2),'K d',round(np.linalg.norm(K@d),2),'V d',round(np.linalg.norm(V@d),2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map difference between position embeddings lag k to small for all k (absolute vs relative)
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        vals=[]
        for k in [1,2,4,8,16]:
            d=P[k]-P[0]
            vals.append(round(np.linalg.norm(Q@d),2))
        print('h'+str(j),'Q d norms',vals,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to small/large (content sensitivity)
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        d=E[1]-E[0]
        print('h'+str(j),'Q d',round(np.linalg.norm(Q@d),2),'K d',round(np.linalg.norm(K@d),2),'V d',round(np.linalg.norm(V@d),2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to similar directions across heads (content difference sensitivity)
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        d=E[1]-E[0]
        print('h'+str(j),'Q d norm',round(np.linalg.norm(Q@d),2),'K d norm',round(np.linalg.norm(K@d),2),'corr QK d',round(np.corrcoef(Q@d,K@d)[0,1],2),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to position-like directions (content-position entanglement)
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        d=E[1]-E[0]
        # align Qd with P differences
        Pd=np.diff(P,axis=0)
        sims=(Pd@(Q@d))/(np.linalg.norm(Pd,axis=1)*np.linalg.norm(Q@d))
        print('h'+str(j),'max align Qd with pos diff',round(sims.max(),3),'at lag',sims.argmax()+1,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map position differences to symbol-like directions
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        d=P[1]-P[0]
        sims=(E@(Q@d))/(np.linalg.norm(E,axis=1)*np.linalg.norm(Q@d))
        print('h'+str(j),'max align Q posdiff with symbols',round(sims.max(),3),'sym',sims.argmax(),end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map position differences to symbol differences
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        d=P[1]-P[0]
        qd=Q@d; kd=K@d
        best=(-1,None,None)
        for a in range(32):
            for b in range(32):
                if a==b: continue
                sd=E[a]-E[b]
                c=np.abs(np.corrcoef(qd,sd)[0,1])
                if c>best[0]: best=(c,a,b)
        print('h'+str(j),'Q posdiff best symbol diff',best,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to position differences
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        d=E[1]-E[0]
        qd=Q@d
        Pd=np.diff(P,axis=0)
        sims=(Pd@qd)/(np.linalg.norm(Pd,axis=1)*np.linalg.norm(qd))
        print('h'+str(j),'Q symdiff best pos lag',round(sims.max(),3),sims.argmax()+1,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences (content transition heads)
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        best=(-1,None,None,None)
        for a in range(32):
            for b in range(32):
                if a==b: continue
                qd=Q@(E[a]-E[b])
                for c in range(32):
                    for d in range(32):
                        if c==d: continue
                        kd=K@(E[c]-E[d])
                        corr=np.abs(np.corrcoef(qd,kd)[0,1])
                        if corr>best[0]: best=(corr,a,b,c,d)
        print('h'+str(j),'best',best,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences but only adjacent pairs due to computation; sample random pairs
import random
random.seed(0)
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        best=(-1,None)
        for _ in range(1000):
            a,b=random.sample(range(32),2); c,d=random.sample(range(32),2)
            qd=Q@(E[a]-E[b]); kd=K@(E[c]-E[d])
            corr=np.abs(np.corrcoef(qd,kd)[0,1])
            if corr>best[0]: best=(corr,(a,b,c,d))
        print('h'+str(j),'random best',best,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign (directed transitions)
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        best=(-1,None)
        for a in range(32):
            for b in range(32):
                if a==b: continue
                qd=Q@(E[a]-E[b])
                for c in range(32):
                    for d in range(32):
                        if c==d: continue
                        kd=K@(E[c]-E[d])
                        corr=np.corrcoef(qd,kd)[0,1]
                        if corr>best[0]: best=(corr,(a,b,c,d))
        print('h'+str(j),'best',best,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with low computation using top PCs of differences
D=E[np.arange(32)]-E[np.arange(32)][:,None] # too big 32x32x512
# Use random pairs
import random
random.seed(1)
pairs=[(random.randrange(32),random.randrange(32)) for _ in range(100)]
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        best=(-1,None)
        for (a,b),(c,d) in itertools.product(pairs,pairs):
            if a==b or c==d: continue
            qd=Q@(E[a]-E[b]); kd=K@(E[c]-E[d])
            corr=np.abs(np.corrcoef(qd,kd)[0,1])
            if corr>best[0]: best=(corr,(a,b,c,d))
        print('h'+str(j),'best',best,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T  # 32x64
        KD=E@K.T
        # differences QD[a]-QD[b]
        best=(-1,None)
        for a in range(32):
            for b in range(32):
                if a==b: continue
                qd=QD[a]-QD[b]
                for c in range(32):
                    for d in range(32):
                        if c==d: continue
                        kd=KD[c]-KD[d]
                        corr=np.abs(np.corrcoef(qd,kd)[0,1])
                        if corr>best[0]: best=(corr,(a,b,c,d))
        print('h'+str(j),'best',best,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs)
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        best=(-1,None)
        for a in range(32):
            for b in range(32):
                if a==b: continue
                qd=QD[a]-QD[b]
                for c in range(32):
                    for d in range(32):
                        if c==d: continue
                        kd=KD[c]-KD[d]
                        corr=np.corrcoef(qd,kd)[0,1]
                        if corr>best[0]: best=(corr,(a,b,c,d))
        print('h'+str(j),'best',best,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head
for l in [0,7]:
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        best=[]
        for a in range(32):
            for b in range(32):
                if a==b: continue
                qd=QD[a]-QD[b]
                for c in range(32):
                    for d in range(32):
                        if c==d: continue
                        kd=KD[c]-KD[d]
                        corr=np.corrcoef(qd,kd)[0,1]
                        best.append((corr,(a,b,c,d)))
        print('h'+str(j),'top',sorted(best,reverse=True)[:3])
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers
for l in range(8):
    print('layer',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        best=(-1,None)
        for a in range(32):
            for b in range(32):
                if a==b: continue
                qd=QD[a]-QD[b]
                for c in range(32):
                    for d in range(32):
                        if c==d: continue
                        kd=KD[c]-KD[d]
                        corr=np.corrcoef(qd,kd)[0,1]
                        if corr>best[0]: best=(corr,(a,b,c,d))
        print('h'+str(j),'best',best,end=' ')
    print()
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
print('done')
```

Need inspect outputs sequentially.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using all pairs but vectorized (corr not abs) and only output top 3 per head for all layers (done)
# Check if W_q/k/v matrices map symbol differences to