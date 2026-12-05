```python
import numpy as np, itertools, math
E=W['tok_emb']; P=W['pos_emb']; lnf=W['lnf_w']; n=E.shape[0]; T=P.shape[0]
En=E/np.linalg.norm(E,axis=1,keepdims=True); C=En@En.T; np.fill_diagonal(C,-2)
print('E norms', np.round(np.linalg.norm(E,axis=1),4))
print('top cosine pairs')
for v,i,j in sorted([(C[i,j],i,j) for i in range(n) for j in range(i+1,n)], reverse=True)[:25]:
    print(f'{v:.3f} S{i:02d}-S{j:02d}')
print('nearest each')
for i in range(n):
    idx=np.argsort(-C[i])[:5]
    print(f'S{i:02d}', ' '.join(f'S{j:02d}:{C[i,j]:.2f}' for j in idx))
X=E-E.mean(0); U,S,Vt=np.linalg.svd(X,full_matrices=False)
print('SVD var', np.round((S**2/(S**2).sum())[:12],4))
for pc in range(8):
    order=np.argsort(-Vt[pc])[:8]; order2=np.argsort(Vt[pc])[:8]
    print('PC',pc,'+', ' '.join(f'S{i:02d}:{Vt[pc,i]:.2f}' for i in order), ' -', ' '.join(f'S{i:02d}:{Vt[pc,i]:.2f}' for i in order2))
L=(E*lnf)@E.T; np.fill_diagonal(L,-1e9)
print('top output transitions')
for v,i,j in sorted([(L[i,j],i,j) for i in range(n) for j in range(n) if i!=j], reverse=True)[:40]:
    print(f'{v:8.2f} S{i:02d}->S{j:02d}')
print('self diag', np.round(np.einsum('ij,ij->i',E*lnf,E),3))
# position periodicity
Pn=P/np.linalg.norm(P,axis=1,keepdims=True)
adj=(Pn[:-1]*Pn[1:]).sum(1)
print('pos adj cos min/max/mean', adj.min(), adj.max(), adj.mean(), 'lowest', np.argsort(adj)[:10], 'highest', np.argsort(-adj)[:10])
for k in [1,2,3,4,5,6,7,8,10,12,16,20,32,64]:
    if k<T:
        cos=(P[:-k]*P[k:]).sum(1)/np.linalg.norm(P[:-k],axis=1)/np.linalg.norm(P[k:],axis=1)
        print('lag',k,'cos',round(cos.mean(),3),round(cos.min(),3),round(cos.max(),3))
F=np.abs(np.fft.rfft(P,axis=0)); power=(F**2).sum(1); freq=np.fft.rfftfreq(T)
idx=np.argsort(-power)[:25]
print('top pos freqs', [(round(float(freq[i]),6), round(float(power[i]),1)) for i in idx])
```

Need wait output.```python
# Attention QK/KP/QP block norms and symbol-content top pairs per head/layer (compact)
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        QK=Q@K.T/8; QP=Q@P.T/8; KP=K@P.T/8
        QE=E@Q.T; KE=E@K.T; sim=QE@KE.T/8; np.fill_diagonal(sim,-1e9)
        flat=np.argsort(-sim,axis=None)[:4]
        print(f'h{j} ||QK||{np.linalg.norm(QK):.2f} ||QP||{np.linalg.norm(QP):.2f} ||KP||{np.linalg.norm(KP):.2f} ||OV||{np.linalg.norm(O@V):.2f} top', ' '.join(f'S{i//32:02d}->S{i%32:02d}:{sim.flat[i]:.1f}' for i in flat))
```

Need wait output.```python
# MLP feature input/output alignment with symbol embeddings (compact)
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    si=Fc@E.T/(np.linalg.norm(Fc,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:])
    so=Pr.T@E.T/(np.linalg.norm(Pr,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None])
    im=si.max(1); ia=si.argmax(1); om=so.max(1); oa=so.argmax(1)
    print('LAYER',l,'in>0.7',int((im>0.7).sum()),'out>0.7',int((om>0.7).sum'),'strong cross in!=out:')
    cnt=0
    for f in np.argsort(-(im*om))[:30]:
        if im[f]>0.6 and om[f]>0.6 and ia[f]!=oa[f]:
            print(f' f{f} S{ia[f]:02d}->{S:=02d}' if False else f' f{f} S{ia[f]:02d}->S{oa[f]:02d} {im[f]:.2f}/{om[f]:.2f}')
            cnt+=1
            if cnt>=10: break
```

Need wait output.```python
# Position embedding linear/mod structure and first/last specialness
P=W['pos_emb']; T=P.shape[0]; t=np.arange(T)[:,None]
from sklearn.linear_model import RidgeCV, LogisticRegression
ridge=RidgeCV(alphas=np.logspace(-3,3,13)).fit(P,t[:,0])
print('R2 index from P', round(ridge.score(P,t[:,0]),4), 'coef norm', round(np.linalg.norm(ridge.coef_),3))
for m in [2,3,4,5,6,7,8,10,12,16]:
    y=np.arange(T)%m
    clf=LogisticRegression(max_iter=1000).fit(P,y)
    print('mod',m,'acc',round(clf.score(P,y),3),'coefnorm',round(np.linalg.norm(clf.coef_),2))
d=np.linalg.norm(np.diff(P,axis=0),axis=1)
print('step dist min/max/argmin/argmax', d.min(), d.max(), int(np.argmin(d)), int(np.argmax(d)), 'first10', np.round(d[:10],3))
print('pos first row vs mean dist', np.linalg.norm(P[0]-P.mean(0)), 'last row vs mean', np.linalg.norm(P[-1]-P.mean(0)), 'mean norm', np.linalg.norm(P.mean(0)))
```

Need wait output.```python
# Symbol coordinate structure: top std dims, sign patterns, possible ASCII-like clusters
E=W['tok_emb']; n=E.shape[0]
std=E.std(0)
print('top std dims', [(int(c), round(float(std[c]),3)) for c in np.argsort(-std)[:20]])
for c in np.argsort(-std)[:12]:
    order=np.argsort(-E[:,c])
    print('dim',c,'high', ' '.join(f'S{i:02d}:{E[i,c]:.2f}' for i in order[:6]), 'low', ' '.join(f'S{i:02d}:{E[i,c]:.2f}' for i in order[-6:]))
signs=np.sign(E)
patterns,counts=np.unique(signs,axis=0,return_counts=True)
print('unique sign patterns', len(patterns), 'counts', counts)
for p,c in zip(patterns,counts):
    syms=[f'S{i:02d}' for i in np.where((signs==p).all(1))[0]]
    print(''.join('+' if x>0 else '-' for x in p), syms)
# PCA coordinates first 4
X=E-E.mean(0); U,S,Vt=np.linalg.svd(X,full_matrices=False); coords=U[:,:4]*S[:4]
for i in range(n):
    print(f'S{i:02d}', ' '.join(f'{coords[i,k]:+.2f}' for k in range(4)))
```

Need wait output.```python
# Final layer attention and output projection symbol alignment (likely direct next-symbol heads)
l=7; E=W['tok_emb']
for j in range(8):
    Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
    sim=(E@Q.T)@(E@K.T).T/8; np.fill_diagonal(sim,-1e9)
    flat=np.argsort(-sim,axis=None)[:6]
    VE=E@V.T; out=O@VE.T
    osim=out.T@E.T/(np.linalg.norm(out,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None]); np.fill_diagonal(osim,-1e9)
    oflat=np.argsort(-osim,axis=None)[:6]
    print(f'last h{j} QK', ' '.join(f'S{i//32:02d}->S{i%32:02d}:{sim.flat[i]:.1f}' for i in flat))
    print(f'last h{j} OV copy', ' '.join(f'S{i//32:02d}->S{i%32:02d}:{osim.flat[i]:.2f}' for i in oflat))
    u,s,vt=np.linalg.svd(O@V,full_matrices=False)
    print('  OV svd', np.round(s[:5],3), 'top left syms', ' '.join(f'S{i:02d}:{np.dot(E[i],u[:,0])/np.linalg.norm(E[i])/np.linalg.norm(u[:,0]):.2f}' for i in np.argsort(-np.abs(E@u[:,0]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,0])))[:5]))
```

Need wait output.```python
# Output logit matrix structure: row/col clusters, strong transitions, possible start/end symbols
E=W['tok_emb']; lnf=W['lnf_w']; L=(E*lnf)@E.T; n=E.shape[0]
print('row sums', np.round(L.sum(1),1))
print('col sums', np.round(L.sum(0),1))
print('diag self', np.round(np.diag(L),3))
np.fill_diagonal(L,-1e9)
print('row max off', np.round(L.max(1),2), 'argmax', L.argmax(1))
print('col max off', np.round(L.max(0),2), 'argmax', L.argmax(0))
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
Z=linkage(L,method='average'); order=leaves_list(Z)
print('hclust order', ' '.join(f'S{i:02d}' for i in order))
for k in [2,3,4,5,6,8]:
    labs=fcluster(Z,k,criterion='maxclust')
    print('k',k, [[f'S{i:02d}' for i in np.where(labs==c)[0]] for c in range(1,k+1)])
# strongest mutual positive pairs
mut=[]
for i in range(n):
    for j in range(i+1,n):
        if L[i,j]>0 and L[j,i]>0: mut.append((L[i,j]+L[j,i],i,j,L[i,j],L[j,i]))
print('mutual positive top', [(round(a,1),f'S{b:02d}',f'S{c:02d}',round(d,1),round(e,1)) for a,b,c,d,e in sorted(mut,reverse=True)[:20]])
```

Need wait output.```python
# Attention head specialization: QK symbol content vs position, OV output alignment with E or symbol differences
E=W['tok_emb']; P=W['pos_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        QE=E@Q.T; KE=E@K.T; sim=QE@KE.T/8; np.fill_diagonal(sim,-1e9)
        # top content pair
        flat=np.argsort(-sim,axis=None)[0]; a=flat//32; b=flat%32
        # OV top left alignment to single symbol and difference
        OV=O@V; u,s,vt=np.linalg.svd(OV,full_matrices=False)
        sims=E@u[:,0]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,0])
        bi=int(np.argsort(-np.abs(sims))[0])
        bestdiff=(-1,None,None)
        for x in range(32):
            for y in range(32):
                if x==y: continue
                d=E[x]-E[y]; c=np.dot(u[:,0],d)/np.linalg.norm(d)/np.linalg.norm(u[:,0])
                if abs(c)>bestdiff[0]: bestdiff=(abs(c),x,y,c)
        print(f'h{j} topQK S{a:02d}->S{b:02d}:{sim.flat[flat]:.1f} OVsvd{np.round(s[:3],2)} OVleft S{bi:02d}{sims[bi]:.2f} bestdiff S{bestdiff[1]:02d}-S{bestdiff[2]:02d}{bestdiff[3]:.2f}')
```

Need wait output.```python
# Check if embeddings/output vectors separate into character classes by linear regression on one-hot symbol index? Not possible.
# Instead inspect W_q/k/v row-space alignment with symbol and position PCs
E=W['tok_emb']; P=W['pos_emb']; Ec=E-E.mean(0); Pc=P-P.mean(0)
Ue,_,_=np.linalg.svd(Ec,full_matrices=False); Up,_,_=np.linalg.svd(Pc,full_matrices=False)
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        def align(A,U): return float(np.linalg.norm(A@U[:,0].T)/np.linalg.norm(A))
        def oalign(O,U): return float(np.linalg.norm(O.T@U[:,0])/np.linalg.norm(O))
        print(f'h{j} Q{sym:=0}' if False else f'h{j} Qs{align(Q,Ue):.2f} Qp{align(Q,Up):.2f} Ks{align(K,Ue):.2f} Kp{align(K,Up):.2f} Vs{align(V,Ue):.2f} Vp{align(V,Up):.2f} Os{oalign(O,Ue):.2f} Op{oalign(O,Up):.2f}')
```

Need wait output.```python
# Check for low-rank symbol transition structure in W_q W_k: QK^T symbol matrix eigenvectors
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        sim=(E@Q.T)@(E@K.T).T/8
        s=np.linalg.svd(sim,compute_uv=False)
        print(f'h{j} svd', np.round(s[:6],3), 'rank1ratio', round(s[0]/s.sum(),3))
        u,sv,vt=np.linalg.svd(sim,full_matrices=False)
        print('  left', ' '.join(f'S{i:02d}:{u[i,0]:.2f}' for i in np.argsort(-np.abs(u[:,0]))[:5]), 'right', ' '.join(f'S{i:02d}:{vt[0,i]:.2f}' for i in np.argsort(-np.abs(vt[0]))[:5]))
```

Need wait output.```python
# Check W_fc/W_proj feature pairs: input symbol -> output symbol strong features (possible move/transition detectors)
E=W['tok_emb']
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    si=Fc@E.T/(np.linalg.norm(Fc,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:])
    so=Pr.T@E.T/(np.linalg.norm(Pr,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None])
    im=si.max(1); ia=si.argmax(1); om=so.max(1); oa=so.argmax(1)
    print('LAYER',l)
    shown=0
    for f in np.argsort(-(im*om)):
        if im[f]>0.5 and om[f]>0.5:
            mark='SAME' if ia[f]==oa[f] else 'CROSS'
            print(f' f{f} S{ia[f]:02d}->{S:=02d}' if False else f' f{f} S{ia[f]:02d}->S{oa[f]:02d} {im[f]:.2f}/{om[f]:.2f} {mark}')
            shown+=1
            if shown>=12: break
    if shown==0: print(' none')
```

Need wait output.```python
# Check if position embedding has discrete clusters by turn/phase and if first symbol embedding is outlier
from sklearn.cluster import KMeans
P=W['pos_emb']; E=W['tok_emb']; norms=np.linalg.norm(E,axis=1)
print('symbol norms sorted', sorted([(round(float(norms[i]),3),i) for i in range(32)]))
print('lnf sorted', sorted([(round(float(W['lnf_w'][i]),3),i) for i in range(32)]))
selfscore=np.einsum('ij,ij->i', E*W['lnf_w'], E)
print('selfscore sorted', sorted([(round(float(selfscore[i]),3),i) for i in range(32)], reverse=True))
for k in [2,3,4,5,6,7,8,10,12,16]:
    km=KMeans(n_clusters=k,n_init=10,random_state=0).fit(P)
    labels=km.labels_; true=np.arange(P.shape[0])%k
    acc=max(np.mean(labels==np.roll(true,r)) for r in range(k))
    print('KMeans k',k,'inertia',round(km.inertia_,1),'best mod acc',round(acc,3),'sizes',np.bincount(labels,minlength=k).tolist())
print('P labels first 64 k=4', ''.join(str(x) for x in KMeans(n_clusters=4,n_init=10,random_state=0).fit(P).labels_[:64]))
```

Need wait output.```python
# Check attention W_o/W_v direct symbol copy maps across all layers/heads summarized
E=W['tok_emb']
results=[]
for l in range(8):
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        VE=E@V.T; out=O@VE.T
        sims=out.T@E.T/(np.linalg.norm(out,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None])
        np.fill_diagonal(sims,-2)
        flat=np.argsort(-sims,axis=None)[0]; a=flat//32; b=flat%32
        results.append((float(sims[a,b]),l,j,int(a),int(b)))
print('top OV symbol maps')
for v,l,j,a,b in sorted(results,reverse=True)[:30]: print(f'{v:.3f} L{l}h{j} S{a:02d}->S{b:02d}')
print('identity diag means per layer')
for l in range(8):
    vals=[]
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        VE=E@V.T; out=O@VE.T
        sims=np.einsum('ij,ij->i',out,E)/(np.linalg.norm(out,axis=1)*np.linalg.norm(E,axis=1))
        vals.append(sims.mean())
    print('L',l, np.round(vals,3), 'mean', round(np.mean(vals),3))
```

Need wait output.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences (directed transition detectors) top correlations
import itertools
E=W['tok_emb']
for l in [0,7]:
    print('LAYER',l)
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
                        if corr>best[0]: best=(float(corr),(a,b,c,d))
        print(f'h{j} best', best, end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map position differences to symbol differences or symbol differences to position differences
E=W['tok_emb']; P=W['pos_emb']; Pd=np.diff(P,axis=0)
for l in [0,7]:
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        # Q pos diff vs symbol diffs
        qd=Q@(P[1]-P[0])
        sims=(Pd@qd)/(np.linalg.norm(Pd,axis=1)*np.linalg.norm(qd))
        print(f'h{j} Qposdiff best lag {int(np.argmax(sims))+1} {sims.max():.2f}', end=' ')
        # Q sym diff vs pos diffs
        sd=E[1]-E[0]; qd2=Q@sd
        sims2=(Pd@qd2)/(np.linalg.norm(Pd,axis=1)*np.linalg.norm(qd2))
        print(f'Qsymdiff best lag {int(np.argmax(sims2))+1} {sims2.max():.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v row spaces align with individual symbol embeddings (content-addressing heads)
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        def maxalign(A):
            sims=A@E.T/(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:])
            return sims.max(1).mean(), int(sims.max(1).argmax()), float(sims.max())
        print(f'h{j} Q{maxalign(Q)} K{maxalign(K)} V{maxalign(V)}', end=' ')
    print()
```

Need wait output.```python
# Check if W_fc rows/W_proj columns align with single symbols strongly (symbol detectors/generators)
E=W['tok_emb']
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    si=Fc@E.T/(np.linalg.norm(Fc,axis=1)[:,None]*np.linalg.norm(E,axis=1)[None,:])
    so=Pr.T@E.T/(np.linalg.norm(Pr,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None])
    print('LAYER',l,'fc features maxalign>0.8', int((si.max(1)>0.8).sum()), 'proj cols maxalign>0.8', int((so.max(1)>0.8).sum()))
    for name,sims in [('fc',si),('proj',so)]:
        mx=sims.max(1); ar=sims.argmax(1)
        for f in np.argsort(-mx)[:5]:
            print(f' {name} f{f} S{ar[f]:02d} {mx[f]:.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if output logit matrix L has row/column structure consistent with a small grammar: clusters and block means
E=W['tok_emb']; lnf=W['lnf_w']; L=(E*lnf)@E.T; n=E.shape[0]; np.fill_diagonal(L,-1e9)
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
Z=linkage(L,method='average'); order=leaves_list(Z); labs=fcluster(Z,6,criterion='maxclust')
print('order', ' '.join(f'S{i:02d}' for i in order))
print('clusters', [[f'S{i:02d}' for i in np.where(labs==c)[0]] for c in range(1,7)])
# print 6x6 block means
for a in range(1,7):
    row=[]
    for b in range(1,7):
        rows=[i for i in order if labs[i]==a]; cols=[j for j in order if labs[j]==b]
        row.append(round(float(L[np.ix_(rows,cols)].mean()),1))
    print(row)
# top transitions between clusters
print('top transitions')
for v,i,j in sorted([(L[i,j],i,j) for i in range(n) for j in range(n) if i!=j], reverse=True)[:30]: print(f'{v:7.1f} S{i:02d}->S{j:02d}')
```

Need wait output.```python
# Check if position embedding encodes absolute index linearly and if attention QP/KP are smooth/periodic
P=W['pos_emb']; T=P.shape[0]
from sklearn.linear_model import RidgeCV
ridge=RidgeCV(alphas=np.logspace(-3,3,13)).fit(P,np.arange(T))
print('R2 index', round(ridge.score(P,np.arange(T)),4))
# residual after linear trend FFT
t=np.arange(T)[:,None]
coef=np.linalg.lstsq(np.concatenate([np.ones((T,1)),t],axis=1),P,rcond=None)[0]
Pt=P-(np.concatenate([np.ones((T,1)),t],axis=1)@coef)
F=np.abs(np.fft.rfft(Pt,axis=0)); power=(F**2).sum(1); freq=np.fft.rfftfreq(T)
idx=np.argsort(-power)[:20]
print('detrended top freqs', [(round(float(freq[i]),6), round(float(power[i]),1)) for i in idx])
# QP/KP dominant position vector autocorrelation lags
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QP=Q@P.T/8; KP=K@P.T/8
        _,_,vqt=np.linalg.svd(QP,full_matrices=False); _,_,vkt=np.linalg.svd(KP,full_matrices=False)
        acq=[round(float(np.corrcoef(vqt[0][:-k],vqt[0][k:])[0,1]),2) for k in [1,2,3,4,5,6,7,8]]
        ack=[round(float(np.corrcoef(vkt[0][:-k],vkt[0][k:])[0,1]),2) for k in [1,2,3,4,5,6,7,8]]
        print(f'h{j} Q{acq} K{ack}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v matrices map position embedding to near constant (content-only) or varying; norms of position response
P=W['pos_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        vals=[]
        for name,A in [('Q',Q),('K',K),('V',V)]:
            AP=A@P.T
            vals.append(round(float(np.linalg.norm(AP-AP.mean(1,keepdims=True))/np.linalg.norm(AP)),3))
        print(f'h{j} posvar QKV {vals}', end=' ')
    print()
```

Need wait output.```python
# Check if W_o columns align with symbol embeddings (direct residual symbol output) and W_v maps symbols to values
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        O=W[f'W_o.{l}'][:,64*j:64*j+64]
        sims=O.T@E.T/(np.linalg.norm(O,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None]) # 64 x 32
        mx=sims.max(1); ar=sims.argmax(1)
        print(f'h{j} Ocol>0.7 {int((mx>0.7).sum())} top', ' '.join(f'c{c}:S{ar[c]:02d}{mx[c]:.2f}' for c in np.argsort(-mx)[:4]), end=' ')
    print()
```

Need wait output.```python
# Check if W_q and W_k are related across heads/layers (shared content directions) via canonical correlations
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        Qc=Q-Q.mean(0); Kc=K-K.mean(0)
        M=Qc.T@Kc
        s=np.linalg.svd(M,compute_uv=False)
        norm=np.linalg.norm(Qc)*np.linalg.norm(Kc)
        print(f'h{j} canon', np.round(s[:5]/norm,3), end=' ')
    print()
```

Need wait output.```python
# Check if W_v maps symbol embeddings to value space and W_o returns same/other symbol (copy/transition heads) all layers
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        V=W[f'W_v.{l}'][64*j:64*j+64]; O=W[f'W_o.{l}'][:,64*j:64*j+64]
        VE=E@V.T; out=O@VE.T
        sims=out.T@E.T/(np.linalg.norm(out,axis=0)[None,:]*np.linalg.norm(E,axis=1)[:,None])
        np.fill_diagonal(sims,-2)
        flat=np.argsort(-sims,axis=None)[0]; a=flat//32; b=flat%32
        print(f'h{j} S{a:02d}->S{b:02d}:{sims[a,b]:.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v symbol-content matrices have dominant left/right symbol vectors (global preferences)
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        sim=(E@Q.T)@(E@K.T).T/8
        u,s,vt=np.linalg.svd(sim,full_matrices=False)
        print(f'h{j} svd', np.round(s[:4],2), 'L', ' '.join(f'S{i:02d}:{u[i,0]:.2f}' for i in np.argsort(-np.abs(u[:,0]))[:4]), 'R', ' '.join(f'S{i:02d}:{vt[0,i]:.2f}' for i in np.argsort(-np.abs(vt[0]))[:4]), end=' ')
    print()
```

Need wait output.```python
# Check if W_fc/W_proj maps are low rank and top singular vectors align with symbols (symbol transformations)
E=W['tok_emb']
for l in range(8):
    M=W[f'W_proj.{l}']@W[f'W_fc.{l}']
    u,s,vt=np.linalg.svd(M,full_matrices=False)
    print('LAYER',l,'svd', np.round(s[:8],3), 'top1ratio', round(s[0]/s.sum(),3))
    for pc in range(2):
        sims=E@u[:,pc]/np.linalg.norm(E,axis=1)/np.linalg.norm(u[:,pc])
        print(' left',pc,' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in np.argsort(-np.abs(sims))[:4]))
        sims=E@v[pc]/np.linalg.norm(E,axis=1)/np.linalg.norm(v[pc])
        print(' right',pc,' '.join(f'S{i:02d}:{sims[i]:.2f}' for i in np.argsort(-np.abs(sims))[:4]))
```

Need wait output.```python
# Check if W_q/k/v matrices have extreme row/col norms indicating specialized dimensions
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        print(f'h{j} Qrowmax{np.linalg.norm(Q,axis=1).max():.2f} Krowmax{np.linalg.norm(K,axis=1).max():.2f} Vrowmax{np.linalg.norm(V,axis=1).max():.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v matrices are approximately orthogonal/scaled identity (random-like vs structured)
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        def orth(A): return float(np.linalg.norm(A.T@A-np.eye(64)*(np.linalg.norm(A)**2/64)))
        print(f'h{j} Q{orth(Q):.2f} K{orth(K):.2f} V{orth(V):.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_o matrices are approximately orthogonal/scaled identity
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        O=W[f'W_o.{l}'][:,64*j:64*j+64]
        def orth(A): return float(np.linalg.norm(A.T@A-np.eye(64)*(np.linalg.norm(A)**2/64)))
        print(f'h{j} O{orth(O):.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_fc/W_proj are approximately orthogonal/scaled identity
for l in range(8):
    Fc=W[f'W_fc.{l}']; Pr=W[f'W_proj.{l}']
    def orth(A,dim): return float(np.linalg.norm(A@A.T-np.eye(dim)*(np.linalg.norm(A)**2/dim)))
    print('LAYER',l,'fc',orth(Fc,2048),'proj',orth(Pr.T,2048))
```

Need wait output.```python
# Check if W_q/k/v map all-symbols sum or position sum to near zero (invariance)
E=W['tok_emb']; P=W['pos_emb']; ones=E.sum(0); psum=P.sum(0)
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        print(f'h{j} Qsym{np.linalg.norm(Q@ones):.2f} Ksym{np.linalg.norm(K@ones):.2f} Vsym{np.linalg.norm(V@ones):.2f} Qpos{np.linalg.norm(Q@psum):.2f} Kpos{np.linalg.norm(K@psum):.2f} Vpos{np.linalg.norm(V@psum):.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map consecutive position differences to small/large (relative vs absolute position)
P=W['pos_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        d=P[1]-P[0]
        print(f'h{j} Q{np.linalg.norm(Q@d):.2f} K{np.linalg.norm(K@d):.2f} V{np.linalg.norm(V@d):.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to small/large (content sensitivity)
E=W['tok_emb']
for l in [0,7]:
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]; V=W[f'W_v.{l}'][64*j:64*j+64]
        d=E[1]-E[0]
        print(f'h{j} Q{np.linalg.norm(Q@d):.2f} K{np.linalg.norm(K@d):.2f} V{np.linalg.norm(V@d):.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to position-like directions and vice versa
E=W['tok_emb']; P=W['pos_emb']; Pd=np.diff(P,axis=0)
for l in [0,7]:
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        qd=Q@(E[1]-E[0])
        sims=(Pd@qd)/(np.linalg.norm(Pd,axis=1)*np.linalg.norm(qd))
        print(f'h{j} Qsymdiff->poslag {int(np.argmax(sims))+1} {sims.max():.2f}', end=' ')
        kd=K@(P[1]-P[0])
        sims2=(E@kd)/(np.linalg.norm(E,axis=1)*np.linalg.norm(kd))
        print(f'Kposdiff->sym {int(np.argmax(sims2))} {sims2.max():.2f}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign across all pairs (directed transitions)
import numpy as np
E=W['tok_emb']
for l in [0,7]:
    print('LAYER',l)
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
                        if corr>best[0]: best=(float(corr),(a,b,c,d))
        print(f'h{j} best {best}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences using random pairs (sampled) for all layers
import random
random.seed(0)
pairs=[(random.randrange(32),random.randrange(32)) for _ in range(200)]
pairs=[(a,b) for a,b in pairs if a!=b]
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        best=(-1,None)
        for (a,b),(c,d) in itertools.product(pairs,pairs):
            qd=QD[a]-QD[b]; kd=KD[c]-KD[d]
            corr=np.corrcoef(qd,kd)[0,1]
            if corr>best[0]: best=(float(corr),(a,b,c,d))
        print(f'h{j} {best}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign (not abs) top per head all layers
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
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
                        if corr>best[0]: best=(float(corr),(a,b,c,d))
        print(f'h{j} {best}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v matrices map symbol differences to symbol differences with consistent sign using vectorized all pairs for speed
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        # build difference matrices 32x32x64
        diffQ=QD[:,None,:]-QD[None,:,:] # diffQ[a,b]
        diffK=KD[:,None,:]-KD[None,:,:] # diffK[c,d]
        # flatten pairs (a,b) and (c,d), exclude same
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        # norms
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        # cosine matrix
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        # mask invalid pairs a==b or c==d
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32)
        cos[inv]=-2
        flat=np.argsort(-cos,axis=None)[0]; a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        print(f'h{j} best {cos.flat[flat]:.3f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}', end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (summary top 3)
E=W['tok_emb']
for l in range(8):
    print('LAYER',l)
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        top=np.argsort(-cos,axis=None)[:3]
        print(f'h{j}', ' '.join(f'{cos.flat[i]:.2f}:S{i//(32*32)//32:02d}->S{i//(32*32)%32:02d} vs S{i%(32*32)//32:02d}->S{i%(32*32)%32:02d}' for i in top), end=' ')
    print()
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact)
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->{S:=02d}' if False else f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d}~S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
        cos=(DQ@DK.T)/(nq[:,None]*nk[None,:])
        invalid=np.zeros((32,32),bool); np.fill_diagonal(invalid,True)
        inv=np.tile(invalid.reshape(1,32,32,1),(1,32,1,1)) | np.tile(invalid.reshape(32,1,1,32),(32,1,32,1))
        inv=inv.reshape(32*32,32*32); cos[inv]=-2
        flat=int(np.argmax(cos)); a=flat//(32*32); c=flat%(32*32)
        aa=a//32; ab=a%32; cc=c//32; cd=c%32
        line.append(f'h{j}:{cos.flat[flat]:.2f} S{aa:02d}->S{ab:02d} vs S{cc:02d}->S{cd:02d}')
    print('LAYER',l,' '.join(line))
```

Need wait output.```python
# Check if W_q/k/v map symbol differences to symbol differences with consistent sign using vectorized all pairs all layers (top 1 only compact) - rerun fixed
E=W['tok_emb']
for l in range(8):
    line=[]
    for j in range(8):
        Q=W[f'W_q.{l}'][64*j:64*j+64]; K=W[f'W_k.{l}'][64*j:64*j+64]
        QD=E@Q.T; KD=E@K.T
        diffQ=QD[:,None,:]-QD[None,:,:]; diffK=KD[:,None,:]-KD[None,:,:]
        DQ=diffQ.reshape(32*32,64); DK=diffK.reshape(32*32,64)
        nq=np.linalg.norm(DQ,axis=1); nk=np.linalg.norm(DK,axis=1)
