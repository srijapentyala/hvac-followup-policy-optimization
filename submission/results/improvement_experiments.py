"""Archived experiment script (run from anywhere: python results/improvement_experiments.py). Slow: ~1 h."""
import sys, json, copy, numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import train as T, policy as P, evaluate as E
S=str(HERE)+'/'
OBJ=("price_objection","competitor","ask_spouse","timing_delay")
def extra(o):
    sig=o.get('customer_signal'); tr=o.get('track_hint'); ev={'none':0,'low':1,'medium':2,'high':3}.get(o.get('estimate_value_bucket'),0)
    obj=1.0 if sig in OBJ else 0.0; pos=1.0 if sig=='positive' else 0.0
    f=[]
    for t in ('deal','nurture','relationship'):
        it=1.0 if tr==t else 0.0
        f+= [obj*it, pos*it, ev*it]
    f+=[obj*ev, pos*ev, obj*o.get('relationship_score',0), obj*(1-o.get('relationship_score',0)),
        3-o.get('turn',0), o.get('user_patience',0)-o.get('ignored_count',0),
        1.0 if o.get('membership_status') in ('expiring','lapsed') else 0.0]
    return f
logs=T.load_logs([T.DEFAULT_DATA/'train_logs.jsonl',T.DEFAULT_DATA/'valid_logs.jsonl'])
D=logs.X.shape[1]
logs.X=np.hstack([logs.X,np.array([extra(o) for o in logs.obs])])
logs.Xn=np.hstack([logs.Xn,np.array([extra(o) for o in logs.next_obs])])
def view(lg,ncol):
    v=copy.copy(lg); v.X=lg.X[:,:ncol]; v.Xn=lg.Xn[:,:ncol]; return v
REG=dict(T.Q_PARAMS)
XREG=dict(REG,max_iter=300,max_leaf_nodes=6,min_samples_leaf=200,l2_regularization=10.0)
def guard(act,obs):
    for i,o in enumerate(obs):
        g=P.guardrail(o)
        if g: act[i]=T.A_IDX[g]
    return act
def fqi(params,ncol):
    def build(tr):
        ms=T.fit_fqi(view(tr,ncol),params=params,verbose=False)
        return lambda X,obs: guard(T.predict_q(ms,X[:,:ncol]).argmax(1),obs)
    return build
def bag(params,ncol,nb=5):
    def build(tr):
        eps=np.unique(tr.episode); rng=np.random.default_rng(11); mss=[]
        for b in range(nb):
            keep=set(rng.choice(eps,int(0.8*len(eps)),replace=False))
            mss.append(T.fit_fqi(view(tr.subset(np.array([e in keep for e in tr.episode])),ncol),params=dict(params,random_state=b),verbose=False))
        return lambda X,obs: guard(np.mean([T.predict_q(m,X[:,:ncol]) for m in mss],0).argmax(1),obs)
    return build
def trust(params,ncol,margin):
    def build(tr):
        ms=T.fit_fqi(view(tr,ncol),params=params,verbose=False)
        def pol(X,obs):
            q=T.predict_q(ms,X[:,:ncol]); best=q.argmax(1)
            r=np.array([T.A_IDX[P.rule_policy(o)] for o in obs])
            gain=q[np.arange(len(q)),best]-q[np.arange(len(q)),r]
            return guard(np.where(gain>margin,best,r),obs)
        return pol
    return build
NE=logs.X.shape[1]
B={'fqi_reg':fqi(REG,D),'fqi_xreg':fqi(XREG,D),'fqi_reg_inter':fqi(REG,NE),'fqi_xreg_inter':fqi(XREG,NE),
   'fqi_reg_bag5':bag(REG,D),'fqi_reg_trust3':trust(REG,D,3.0)}
r=E.crossfit(logs,B,k=4,reference='fqi_reg')
json.dump(r,open(S+'improvement_experiments.json','w'),indent=1)
print(r['logged_policy'])
for n in B:
    v=r[n]; print(f"{n:16s} WDR {v['WDR']:6.2f} PDWIS {v['PDWIS']:6.2f} DM {v['DM']:6.2f} | vs fqi_reg: WDR {v['WDR_vs_ref']:+.2f} [{v['WDR_vs_ref_lo']:+.2f},{v['WDR_vs_ref_hi']:+.2f}] PDWIS {v['PDWIS_vs_ref']:+.2f} [{v['PDWIS_vs_ref_lo']:+.2f},{v['PDWIS_vs_ref_hi']:+.2f}] DM {v['DM_vs_ref']:+.2f} [{v['DM_vs_ref_lo']:+.2f},{v['DM_vs_ref_hi']:+.2f}] ESS {v['ESS_per_fold']:.0f}")
