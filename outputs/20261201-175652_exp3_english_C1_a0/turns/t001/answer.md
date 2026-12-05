```python
import numpy as np
print('keys', len(W), sorted(W.keys())[:20], sorted(W.keys())[-20:])
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
for name in ['tok_emb','pos_emb','lnf_w','lnf_b','W_out','b_out']:
    print(name, name in W)
for l in range(LAYERS):
    for base in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        name=f'{base}.{l}'
        if name in W:
            a=W[name]
            print(name, a.shape, 'mean %.6f std %.6f absmax %.6f norm %.6f' % (a.mean(), a.std(), np.abs(a).max(), np.linalg.norm(a)))
print('lnf', W['lnf_w'].mean(), W['lnf_w'].std(), W['lnf_b'].mean(), W['lnf_b'].std(), 'W_out', W['W_out'].shape, W['W_out'].mean(), W['W_out'].std(), 'b_out', W['b_out'].mean(), W['b_out'].std())
# per head metrics
print('\nhead metrics')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][:,s]  # (d,hd)? careful code q=h @ W_q.T, W_q (d,d), rows out features. q[:,s]=h @ W_q[:,s].T? Actually code q=h @ p[W_q].T then q[:,s]. So W_q rows are output dims; head j uses rows s of W_q. Let's inspect both.
        print('L%dH%d'% (l,j), end=' ')
    print()
```

Need correct orientation: Code q = h @ W_q.T. W_q shape (d,d). q[:,s] = h @ W_q.T[:,s] = h @ (W_q[s,:].T). So head j uses rows s of W_q (output dims), i.e. W_q[s,:] shape (hd,d). Similarly W_k[s,:], W_v[s,:]. W_o: out @ W_o.T; contribution from head s = (att@V_h) @ W_o.T[s,:] = (att@V_h) @ W_o[:,s].T. So W_o columns s. Good. My code above used W_q[:,s] wrong. Need rerun with correct. Also note W_fc shape (1536,384): h @ W_fc.T -> hidden = h @ W_fc.T (n,1536), so W_fc rows are hidden units, columns input. W_proj shape (384,1536): hidden @ W_proj.T, rows output dims, so contribution uses W_proj[s?]?? MLP output x += relu(h @ W_fc.T) @ W_proj.T. W_proj shape (d, hidden); W_proj.T shape (hidden,d); output dim rows of W_proj. Fine.

Let's run correct metrics.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=140)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
print('nkeys', len(W))
missing=[name for name in ['tok_emb','pos_emb','lnf_w','lnf_b','W_out','b_out'] if name not in W]
print('missing output/input', missing)
for l in range(LAYERS):
    row=[]
    for base in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        a=W[f'{base}.{l}']
        row.append((base, a.shape, round(float(a.mean()),6), round(float(a.std()),6), round(float(np.abs(a).max()),6), round(float(np.linalg.norm(a)),6)))
    print('LAYER',l)
    for base,shape,m,st,mx,norm in row:
        print(' ', base, shape, 'mean',m,'std',st,'absmax',mx,'norm',norm)
print('lnf_w mean/std', W['lnf_w'].mean(), W['lnf_w'].std(), 'lnf_b', W['lnf_b'].mean(), W['lnf_b'].std())
print('W_out', W['W_out'].shape, W['W_out'].mean(), W['W_out'].std(), np.abs(W['W_out']).max(), np.linalg.norm(W['W_out']), 'b_out', W['b_out'].mean(), W['b_out'].std())
print('\nPer-head metrics (rows s of W_q/k/v, columns s of W_o):')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]   # (hd,d)
        K=W[f'W_k.{l}'][s,:]
        V=W[f'W_v.{l}'][s,:]
        Wo=W[f'W_o.{l}'][:,s]  # (d,hd)
        C=Q @ K.T             # (hd,hd) query-key compatibility in head space
        # value->residual low rank A=Wo @ V (d,d)
        A=Wo @ V
        # query->? output? Q and Wo alignment: compute canonical correlations between row spaces of Q,K,V and column space of Wo via SVD norms
        def svd_norms(X):
            return np.linalg.svd(X, compute_uv=False)
        print(f'L{l}H{j}: norm Q/K/V/Wo', [round(float(np.linalg.norm(x)),3) for x in [Q,K,V,Wo]],
              'std', [round(float(x.std()),4) for x in [Q,K,V,Wo]],
              'C sv', np.round(svd_norms(C)[:4],3), 'C trace', round(float(C.trace()),3), 'C symdiff', round(float(np.abs(C-C.T).max()),4),
              'A sv', np.round(svd_norms(A)[:4],3), 'A norm', round(float(np.linalg.norm(A)),3),
              'QK rowcorr mean', round(float(np.corrcoef(Q, rowvar=False).mean()) if Q.shape[0]>1 else 0,3))
```

Need see output.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
print('nkeys', len(W))
print('missing', [name for name in ['tok_emb','pos_emb','lnf_w','lnf_b','W_out','b_out'] if name not in W])
for l in range(LAYERS):
    print('LAYER', l)
    for base in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        a=W[f'{base}.{l}']
        print(f'  {base:8s} {str(a.shape):14s} mean {a.mean(): .6f} std {a.std(): .6f} absmax {np.abs(a).max(): .6f} norm {np.linalg.norm(a): .6f}')
print('lnf_w mean/std', float(W['lnf_w'].mean()), float(W['lnf_w'].std()), 'lnf_b', float(W['lnf_b'].mean()), float(W['lnf_b'].std()))
print('W_out', W['W_out'].shape, 'mean', float(W['W_out'].mean()), 'std', float(W['W_out'].std()), 'absmax', float(np.abs(W['W_out']).max()), 'norm', float(np.linalg.norm(W['W_out'])), 'b_out', float(W['b_out'].mean()), float(W['b_out'].std()))
print('\nPer-head metrics (head rows s of W_q/k/v; Wo columns s):')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        C=Q @ K.T
        A=Wo @ V
        print(f'L{l}H{j} norms', [round(float(np.linalg.norm(x)),3) for x in [Q,K,V,Wo]],
              'stds', [round(float(x.std()),4) for x in [Q,K,V,Wo]],
              'Csv', np.round(np.linalg.svd(C, compute_uv=False)[:4],3),
              'Ctrace', round(float(C.trace()),3), 'Csymdiff', round(float(np.abs(C-C.T).max()),4),
              'Asv', np.round(np.linalg.svd(A, compute_uv=False)[:4],3), 'Anorm', round(float(np.linalg.norm(A)),3))
```

It seems previous code outputs not shown? We need continue with tool. We can run code. Need include exactly one code block. Let's run corrected.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
print('nkeys', len(W))
print('missing', [name for name in ['tok_emb','pos_emb','lnf_w','lnf_b','W_out','b_out'] if name not in W])
for l in range(LAYERS):
    print('LAYER', l)
    for base in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        a=W[f'{base}.{l}']
        print(f'  {base:8s} {str(a.shape):14s} mean {a.mean(): .6f} std {a.std(): .6f} absmax {np.abs(a).max(): .6f} norm {np.linalg.norm(a): .6f}')
print('lnf_w mean/std', float(W['lnf_w'].mean()), float(W['lnf_w'].std()), 'lnf_b', float(W['lnf_b'].mean()), float(W['lnf_b'].std()))
print('W_out', W['W_out'].shape, 'mean', float(W['W_out'].mean()), 'std', float(W['W_out'].std()), 'absmax', float(np.abs(W['W_out']).max()), 'norm', float(np.linalg.norm(W['W_out'])), 'b_out', float(W['b_out'].mean()), float(W['b_out'].std()))
print('\nPer-head metrics (head rows s of W_q/k/v; Wo columns s):')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        C=Q @ K.T
        A=Wo @ V
        print(f'L{l}H{j} norms', [round(float(np.linalg.norm(x)),3) for x in [Q,K,V,Wo]],
              'stds', [round(float(x.std()),4) for x in [Q,K,V,Wo]],
              'Csv', np.round(np.linalg.svd(C, compute_uv=False)[:4],3),
              'Ctrace', round(float(C.trace()),3), 'Csymdiff', round(float(np.abs(C-C.T).max()),4),
              'Asv', np.round(np.linalg.svd(A, compute_uv=False)[:4],3), 'Anorm', round(float(np.linalg.norm(A)),3))
```

We need proceed. We have no output yet in this conversation except user. We need run code via assistant. Let's do it.```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
d=384; HEADS=6; LAYERS=4; hd=d//HEADS
print('nkeys', len(W))
print('missing', [name for name in ['tok_emb','pos_emb','lnf_w','lnf_b','W_out','b_out'] if name not in W])
for l in range(LAYERS):
    print('LAYER', l)
    for base in ['ln1_w','ln1_b','W_q','W_k','W_v','W_o','ln2_w','ln2_b','W_fc','W_proj']:
        a=W[f'{base}.{l}']
        print(f'  {base:8s} {str(a.shape):14s} mean {a.mean(): .6f} std {a.std(): .6f} absmax {np.abs(a).max(): .6f} norm {np.linalg.norm(a): .6f}')
print('lnf_w mean/std', float(W['lnf_w'].mean()), float(W['lnf_w'].std()), 'lnf_b', float(W['lnf_b'].mean()), float(W['lnf_b'].std()))
print('W_out', W['W_out'].shape, 'mean', float(W['W_out'].mean()), 'std', float(W['W_out'].std()), 'absmax', float(np.abs(W['W_out']).max()), 'norm', float(np.linalg.norm(W['W_out'])), 'b_out', float(W['b_out'].mean()), float(W['b_out'].std()))
print('\nPer-head metrics (head rows s of W_q/k/v; Wo columns s):')
for l in range(LAYERS):
    for j in range(HEADS):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s,:]; K=W[f'W_k.{l}'][s,:]; V=W[f'W_v.{l}'][s,:]; Wo=W[f'W_o.{l}'][:,s]
        C=Q @ K.T
        A=Wo @ V
        print(f'L{l}H{j} norms', [round(float(np.linalg.norm(x)),3) for x in [Q,K,V,Wo]],
              'stds', [round(float(x.std()),4) for x in [Q,K,V,Wo]],
              'Csv', np.round(np.linalg.svd(C, compute_uv=False)[:4],3),
              'Ctrace', round(float(C.trace()),3), 'Csymdiff', round(float(np.abs(C-C.T).max()),4),
              'Asv', np.round(np.linalg.svd(A, compute_uv=False)[:4],3), 'Anorm', round(float(np.linalg.norm(A)),3))
```