"""Archived: structured / pooled / monotonic / ensemble Q variants (~15 min). None adopted."""
import sys, json, numpy as np, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent)); sys.path.insert(0,str(HERE))
import train as T, policy as P, evaluate as E
from struct_q import StructQ
from sklearn.ensemble import HistGradientBoostingRegressor
S=str(HERE)+'/'
SMOKE='--smoke' in sys.argv
REG=dict(T.Q_PARAMS)
CLF=dict(max_iter=200,learning_rate=0.05,max_leaf_nodes=8,min_samples_leaf=100,l2_regularization=5.0,random_state=0)
nA=len(T.ACTIONS)
def guard(act,obs):
    for i,o in enumerate(obs):
        g=P.guardrail(o)
        if g: act[i]=T.A_IDX[g]
    return act
def qpol(qfn): return lambda X,obs: guard(qfn(X).argmax(1),obs)
_cache={}
def cached(key,tr,fit):
    k=(key,len(tr),tr.episode[0],tr.episode[-1])
    if k not in _cache: _cache[k]=fit(tr)
    return _cache[k]
# 1 baseline
def fit_reg(tr): ms=T.fit_fqi(tr,params=REG,verbose=False); return lambda X: T.predict_q(ms,X)
# 2 structured
def fit_struct(tr): m=StructQ(nA,REG,CLF).fit(tr); return m.predict_q
# 3 pooled
def fit_pooled(tr, params=dict(REG,max_leaf_nodes=15,max_iter=300)):
    I=np.eye(nA)
    aug=lambda X,a: np.hstack([X,np.repeat(I[[a]],len(X),0)])
    Xa=np.hstack([tr.X,I[tr.a]]); vn=np.zeros(len(tr)); model=None
    for it in range(4):
        y=tr.r+np.where(tr.done,0,vn)
        model=HistGradientBoostingRegressor(**params).fit(Xa,y)
        vn=np.max([model.predict(aug(tr.Xn,a)) for a in range(nA)],0)
    return lambda X: np.column_stack([model.predict(aug(X,a)) for a in range(nA)])
# 4 monotonic
TOUCH={T.A_IDX[a] for a in ['CHECK_IN','ESTIMATE_NUDGE','ASK_OBJECTION','OFFER_SCHEDULING','MEMBERSHIP_TOUCH']}
NAMES=P.feature_names(); IG=NAMES.index('ignored_count'); PA=NAMES.index('user_patience')
def fit_mono(tr):
    D=tr.X.shape[1]; models=[None]*nA; nq=np.zeros((len(tr),nA))
    for it in range(4):
        y=tr.r+np.where(tr.done,0,nq.max(1))
        for a in range(nA):
            cst=np.zeros(D,dtype=int)
            if a in TOUCH: cst[IG]=-1; cst[PA]=1
            m=tr.a==a; models[a]=HistGradientBoostingRegressor(**REG,monotonic_cst=cst).fit(tr.X[m],y[m])
        nq=T.predict_q(models,tr.Xn)
    return lambda X: T.predict_q(models,X)
B={
 'fqi_reg': lambda tr: qpol(cached('reg',tr,fit_reg)),
 'struct_q': lambda tr: qpol(cached('struct',tr,fit_struct)),
 'pooled_q': lambda tr: qpol(fit_pooled(tr)),
 'mono_q': lambda tr: qpol(fit_mono(tr)),
 'ens_reg_struct': lambda tr: qpol((lambda f,g: (lambda X: 0.5*f(X)+0.5*g(X)))(cached('reg',tr,fit_reg),cached('struct',tr,fit_struct))),
}
files=[T.DEFAULT_DATA/'train_logs.jsonl',T.DEFAULT_DATA/'valid_logs.jsonl']
logs=T.load_logs(files)
if SMOKE:
    eps=np.unique(logs.episode)[:3000]; logs=logs.subset(np.isin(logs.episode,eps))
r=E.crossfit(logs,B,k=2 if SMOKE else 4,reference='fqi_reg')
if not SMOKE: json.dump(r,open(S+'innovation_experiments.json','w'),indent=1)
for n in B:
    v=r[n]; print(f"{n:15s} WDR {v['WDR']:6.2f} PDWIS {v['PDWIS']:6.2f} DM {v['DM']:6.2f} | vs fqi_reg: WDR {v['WDR_vs_ref']:+.2f} [{v['WDR_vs_ref_lo']:+.2f},{v['WDR_vs_ref_hi']:+.2f}] PDWIS {v['PDWIS_vs_ref']:+.2f} [{v['PDWIS_vs_ref_lo']:+.2f},{v['PDWIS_vs_ref_hi']:+.2f}] DM {v['DM_vs_ref']:+.2f} ESS {v['ESS_per_fold']:.0f}",flush=True)
