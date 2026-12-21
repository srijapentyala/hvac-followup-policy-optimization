"""Business outcome rates per policy (cross-fitted PDWIS). ~3 min."""
import sys, json, numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import train as T, policy as P, evaluate as E
logs=T.load_logs([T.DEFAULT_DATA/'train_logs.jsonl',T.DEFAULT_DATA/'valid_logs.jsonl'])
EV={'opted_out':'opt-out','sold_estimate':'sold estimate','booked_appointment':'booked appt','membership_converted':'membership converted','positive_review':'positive review','escalated':'escalated','parked':'parked'}
TOUCH={T.A_IDX[a] for a in ['CHECK_IN','ESTIMATE_NUDGE','ASK_OBJECTION','OFFER_SCHEDULING','MEMBERSHIP_TOUCH']}
ids=np.unique(logs.episode); rng=np.random.default_rng(0); fold_of=dict(zip(ids,rng.permutation(len(ids))%4))
rf=np.array([fold_of[e] for e in logs.episode])
B={'simple_rule':E.fixed(E.B.simple_rule),'rule_policy':E.fixed(P.rule_policy),'fqi_policy':E.fqi_builder(T.Q_PARAMS)}
acc={n:{k:[] for k in list(EV.values())+['messages/episode','return']} for n in B}
logged={k:[] for k in list(EV.values())+['messages/episode','return']}
for f in range(4):
    tr,te=logs.subset(rf!=f),logs.subset(rf==f); ep=E.Episodes(te)
    ind={lab:np.zeros((ep.n,E.H)) for lab in EV.values()}; tch=np.zeros((ep.n,E.H))
    v=ep.valid; rows=ep.row[v]
    for o,lab in EV.items(): ind[lab][v]=(te.outcome[rows]==o)
    tch[v]=np.isin(te.a[rows],list(TOUCH))
    for lab in EV.values(): logged[lab].append(ind[lab].sum(1).mean())
    logged['messages/episode'].append(tch.sum(1).mean()); logged['return'].append(ep.returns.mean())
    for n,b in B.items():
        pi=np.asarray(b(tr)(te.X,te.obs)); terms=E.OPETerms(ep,pi,np.zeros((len(te),8)))
        wn=terms.w/terms.w.sum(0,keepdims=True)
        for lab in EV.values(): acc[n][lab].append((wn*ind[lab]).sum())
        # messages under pi: pi's own action is a touch -> weight by w_prev (prob of reaching step under pi)
        wp=terms.w_prev/terms.w_prev.sum(0,keepdims=True)
        pt=np.zeros((ep.n,E.H)); pt[v]=np.isin(pi[rows],list(TOUCH))
        acc[n]['messages/episode'].append((wp*pt).sum()); acc[n]['return'].append((wn*ep.r).sum())
    print('fold',f,flush=True)
out={'old_policy':{k:float(np.mean(x)) for k,x in logged.items()}}
for n in B: out[n]={k:float(np.mean(x)) for k,x in acc[n].items()}
json.dump(out,open(HERE/'outcome_rates.json','w'),indent=1)
keys=list(logged)
print('| metric (per episode) | '+' | '.join(out)+' |'); print('|---|'+'---:|'*len(out))
for k in keys: print(f'| {k} | '+' | '.join(f"{out[n][k]:.3f}" if k!='return' else f"{out[n][k]:.2f}" for n in out)+' |')
