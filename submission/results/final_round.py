"""Final improvement round: exact last turn, per-turn backward induction,
DR policy tree, distilled tree, hyperparameter neighbours. Paired vs fqi_reg."""
import sys, json, numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import train as T, policy as P, evaluate as E
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
SMOKE='--smoke' in sys.argv
REG=dict(T.Q_PARAMS); nA=len(T.ACTIONS); TURN=P.feature_names().index('turn')
def guard(act,obs):
    for i,o in enumerate(obs):
        g=P.guardrail(o)
        if g: act[i]=T.A_IDX[g]
    return act
qpol=lambda qfn: (lambda X,obs: guard(qfn(X).argmax(1),obs))
_c={}
def cached(key,tr,fit):
    k=(key,len(tr),tr.episode[0],tr.episode[-1])
    if k not in _c: _c[k]=fit(tr)
    return _c[k]
def fit_reg(tr,params=REG):
    ms=T.fit_fqi(tr,params=params,verbose=False); return lambda X: T.predict_q(ms,X)
def fit_one(X,y,params=REG):
    return HGB(**params).fit(X,y) if len(y)>=50 else None
def pred(models,X):
    return np.column_stack([m.predict(X) if m is not None else np.full(len(X),-1e9) for m in models])
# 1. exact last turn
def fit_last_exact(tr):
    t3=tr.X[:,TURN]==3
    M3=[fit_one(tr.X[t3&(tr.a==a)],tr.r[t3&(tr.a==a)]) for a in range(nA)]
    early=~t3; Q=[None]*nA
    nt3=tr.Xn[:,TURN]==3; vn=np.zeros(len(tr))
    vn[nt3]=pred(M3,tr.Xn[nt3]).max(1)
    for it in range(3):
        y=tr.r+np.where(tr.done,0,vn)
        Q=[fit_one(tr.X[early&(tr.a==a)],y[early&(tr.a==a)]) for a in range(nA)]
        vn[~nt3]=pred(Q,tr.Xn[~nt3]).max(1)
    def q(X):
        out=pred(Q,X); m=X[:,TURN]==3
        if m.any(): out[m]=pred(M3,X[m])
        return out
    return q
# 2. per-turn backward induction
def fit_perturn(tr):
    M={}; vn=np.zeros(len(tr))
    for t in (3,2,1,0):
        rows=tr.X[:,TURN]==t
        nxt=(tr.Xn[:,TURN]==t+1)&~tr.done
        if t<3 and nxt.any(): vn[nxt]=pred(M[t+1],tr.Xn[nxt]).max(1)
        y=tr.r+np.where(tr.done,0,vn)
        M[t]=[fit_one(tr.X[rows&(tr.a==a)],y[rows&(tr.a==a)]) for a in range(nA)]
    def q(X):
        out=np.zeros((len(X),nA))
        for t in range(4):
            m=X[:,TURN]==t
            if m.any(): out[m]=pred(M[t],X[m])
        return out
    return q
# 3a. DR policy tree
def fit_drtree(tr, depth=6):
    q=cached('reg',tr,fit_reg); Q=q(tr.X); Vn=np.where(tr.done,0,q(tr.Xn).max(1))
    G=Q.copy(); w=np.minimum(1/tr.p,20.0); i=np.arange(len(tr))
    G[i,tr.a]+=w*(tr.r+Vn-Q[i,tr.a])
    tree=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=200,random_state=0).fit(tr.X,G)
    return lambda X,obs: guard(tree.predict(X).argmax(1),obs)
# 3b. distilled tree
def fit_distill(tr, depth=6):
    pol=qpol(cached('reg',tr,fit_reg)); y=pol(tr.X,tr.obs)
    clf=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=100,random_state=0).fit(tr.X,y)
    return lambda X,obs: guard(clf.predict(X),obs)
B={
 'fqi_reg':        lambda tr: qpol(cached('reg',tr,fit_reg)),
 'last_exact':     lambda tr: qpol(fit_last_exact(tr)),
 'perturn':        lambda tr: qpol(fit_perturn(tr)),
 'dr_tree_d6':     fit_drtree,
 'distill_tree_d6':fit_distill,
 'reg_iter300':    lambda tr: qpol(fit_reg(tr,dict(REG,max_iter=300))),
 'reg_leaf12':     lambda tr: qpol(fit_reg(tr,dict(REG,max_leaf_nodes=12))),
}
logs=T.load_logs([T.DEFAULT_DATA/'train_logs.jsonl',T.DEFAULT_DATA/'valid_logs.jsonl'])
if SMOKE: logs=logs.subset(np.isin(logs.episode,np.unique(logs.episode)[:2000]))
r=E.crossfit(logs,B,k=2 if SMOKE else 4,reference='fqi_reg')
if not SMOKE: json.dump(r,open(HERE/'final_round.json','w'),indent=1)
for n in B:
    v=r[n]; print(f"{n:16s} WDR {v['WDR']:6.2f} PDWIS {v['PDWIS']:6.2f} DM {v['DM']:6.2f} | vs ref: WDR {v['WDR_vs_ref']:+.2f} [{v['WDR_vs_ref_lo']:+.2f},{v['WDR_vs_ref_hi']:+.2f}] PDWIS {v['PDWIS_vs_ref']:+.2f} [{v['PDWIS_vs_ref_lo']:+.2f},{v['PDWIS_vs_ref_hi']:+.2f}] DM {v['DM_vs_ref']:+.2f} ESS {v['ESS_per_fold']:.0f}",flush=True)
