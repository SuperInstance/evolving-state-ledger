import numpy as np
N=256; T=100_000
def stream(seed=11):
    rng=np.random.default_rng(seed)
    bias=rng.normal(size=N); bias*=0.002/np.linalg.norm(bias)
    for t in range(T):
        scale=0.05 if rng.random()<0.02 else 0.004
        yield bias+rng.normal(size=N)*scale/np.sqrt(N)
# unconstrained additive (agent memory / exoj writes with no law)
x=np.zeros(N)
for d in stream(): x+=d
print(f"unconstrained additive: ||x||={np.linalg.norm(x):.2f} (bias alone={0.002*T:.0f}) max|x_i|={np.abs(x).max():.2f}")
xref=x/np.linalg.norm(x)
# ledger: exoj convex deformation x<-(1-a)x+a*(x+d/a)?? target = x+d/a unbounded. Instead target bounded: soft write toward proposal direction with mass budget.
# Model: state on ball gamma=||x||^2, H=C-gamma, floor H>=0.1. Write: x+=d, then if gamma>C-floor project (refusal-by-construction, counted).
# Decay credit: x*=0.9995 each turn returns mass to H (forgetting is a ledgered credit, not vanishing).
def ledger(deadband,snap,decay=0.9995,C=1.0,floor=0.1):
    x=np.zeros(N); writes=skips=proj=checks=0; pending=0.0; maxviol=0.0; dirty=0
    R=np.sqrt(C-floor)
    for d in stream():
        x*=decay
        nd=np.linalg.norm(d); pending+=nd
        if nd<deadband: skips+=1
        else:
            cand=x+d; nrm=np.linalg.norm(cand)
            if nrm>R: cand*=R/nrm; proj+=1
            dirty+=int(np.sum(np.abs(cand-x)>1e-9)); x=cand; writes+=1
        if pending>=snap:
            checks+=1; pending=0.0
            maxviol=max(maxviol,max(0.0,floor-(C-np.linalg.norm(x)**2)))
    cos=float(x@xref/np.linalg.norm(x)) if np.linalg.norm(x)>0 else 0
    return np.linalg.norm(x),writes,skips,proj,checks,maxviol,cos,dirty
for db,snap in [(0,1e-12),(0.001,0.05),(0.002,0.05),(0.003,0.1),(0.005,0.1)]:
    nrm,w,s,p,c,v,cos,de=ledger(db,snap)
    print(f"db={db} snap={snap}: ||x||={nrm:.4f} writes={w} skips={s/T:.1%} projections={p} checks={c} ({c/T:.1%} of turns) floor_viol={v:.1e} cos_vs_unconstr_dir={cos:.4f} dirty_evals={de} ({de/(T*N):.1%} of full)")
# no-decay ledger (pure budget, no credit): saturation behaviour
nrm,w,s,p,c,v,cos,de=ledger(0.0,0.05,decay=1.0)
print(f"no-decay db=0: ||x||={nrm:.4f} projections={p} cos={cos:.4f}  <- budget saturates, later writes mostly refused/projected")

print("=== deadband-with-carry (skipped deltas accumulate, snap-flush) ===")
def ledger_carry(deadband,snap,decay=0.9995,C=1.0,floor=0.1):
    x=np.zeros(N); pend=np.zeros(N); writes=checks=proj=0; pend_motion=0.0; dirty=0; maxviol=0.0
    R=np.sqrt(C-floor)
    for d in stream():
        x*=decay; pend+=d; pend_motion+=np.linalg.norm(d)
        if np.linalg.norm(pend)>=deadband:
            cand=x+pend; nrm=np.linalg.norm(cand)
            if nrm>R: cand*=R/nrm; proj+=1
            dirty+=int(np.sum(np.abs(cand-x)>1e-9)); x=cand; pend[:]=0; writes+=1
        if pend_motion>=snap:
            checks+=1; pend_motion=0.0
            maxviol=max(maxviol,max(0.0,floor-(C-np.linalg.norm(x)**2)))
    cos=float(x@xref/np.linalg.norm(x))
    return np.linalg.norm(x),writes,checks,proj,maxviol,cos,dirty
for db in [0.005,0.01,0.02,0.05,0.1]:
    nrm,w,c,p,v,cos,de=ledger_carry(db,0.1)
    print(f"carry db={db}: ||x||={nrm:.4f} writes={w} ({w/T:.1%}) checks={c} projections={p} floor_viol={v:.1e} cos={cos:.4f} dirty={de/(T*N):.1%}")

print("=== decay-credit sizing (budget not saturated) ===")
for decay in [0.9995,0.999,0.995,0.99]:
    nrm,w,c,p,v,cos,de=ledger_carry(0.02,0.1,decay=decay)
    print(f"decay={decay}: ||x||={nrm:.4f} writes={w} projections={p} ({p/max(w,1):.1%} of writes) cos={cos:.4f}")
