"""Archived experiment script (run from anywhere: python results/model_selection.py). Slow: ~1 h."""
import sys, pickle, numpy as np, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import train as T, policy as P, evaluate as E
S=str(HERE)+'/'
logs=T.load_logs([T.DEFAULT_DATA/'train_logs.jsonl',T.DEFAULT_DATA/'valid_logs.jsonl'])
base=dict(T.Q_PARAMS)
REG=dict(base,max_iter=200,max_leaf_nodes=8,min_samples_leaf=100,l2_regularization=5.0)
MID=dict(base,max_iter=400,max_leaf_nodes=15,min_samples_leaf=80)
def park_guard(params):
    def build(tr):
        ms=T.fit_fqi(tr,params=params,verbose=False); g=E.greedy_q(ms)
        def pol(X,obs):
            a=g(X,obs)
            for i,o in enumerate(obs):
                if o['customer_signal']!='unhappy' and (o['ignored_count']>=2 or o['user_patience']<=0): a[i]=T.A_IDX['PARK_THREAD']
            return a
        return pol
    return build
def bag_pess(params,nb=3,kappa=0.5):
    def build(tr):
        eps=np.unique(tr.episode); rng=np.random.default_rng(7); ms=[]
        for b in range(nb):
            keep=set(rng.choice(eps,int(0.7*len(eps)),replace=False))
            ms.append(T.fit_fqi(tr.subset(np.array([e in keep for e in tr.episode])),params=params,verbose=False))
        def pol(X,obs):
            Q=np.stack([T.predict_q(m,X) for m in ms]); s=Q.mean(0)-kappa*Q.std(0); a=s.argmax(1)
            for i,o in enumerate(obs):
                if P.guardrail(o): a[i]=T.A_IDX[P.guardrail(o)]
            return a
        return pol
    return build
builders={'simple_rule':E.fixed(E.B.simple_rule),'rule_policy':E.fixed(P.rule_policy),
 'fqi_default':E.fqi_builder(base),'fqi_reg':E.fqi_builder(REG),'fqi_mid':E.fqi_builder(MID),
 'fqi_mid_parkguard':park_guard(MID),'fqi_mid_bag3_pess':bag_pess(MID)}
r=E.crossfit(logs,builders,k=4)
json.dump(r,open(S+'model_selection.json','w'),indent=1)
for n,v in r.items():
    if n in('protocol','logged_policy'): print(n,v); continue
    print(f"{n:22s} WDR {v['WDR']:6.2f} gain {v['WDR_vs_logged']:+.2f} [{v['WDR_vs_logged_lo']:+.2f},{v['WDR_vs_logged_hi']:+.2f}] PDWIS {v['PDWIS']:6.2f} [{v['PDWIS_lo']:.1f},{v['PDWIS_hi']:.1f}] DM {v['DM']:6.2f} ESS {v['ESS_per_fold']:.0f}")
