"""Automated leakage audit of every fitted adapter and gate coefficients (Table 11)."""
import json,numpy as np,pandas as pd
from common import paths
_p=paths(__doc__);P=str(_p.xcrg/'point')+'/';R=str(_p.tables)+'/'
seeds=[42,17,71,101,202];rows=[];checks=[]
for v in ['Full','No_B1_Composition','No_B2_Retrieval','No_B3_Nonlinear']:
  for k in list(range(5))+['final']:
    for s in seeds:
        f=f'{P}{v}/fold_{k:02d}/seed_{s}.audit.json' if k!='final' else f'{P}{v}/final/seed_{s}.audit.json'
        a=json.load(open(f));fit=set(a['fit_groups']);ev=set(a['evaluation_groups'])
        ga=a.get('gate_audit') or {};gf=set(ga.get('fit_groups',[]));gg=set(ga.get('gate_groups',[]))
        ok=[len(fit&ev)==0, (not ga) or (len(gf&gg)==0 and (gf|gg)==fit and not (gg&ev))]
        for r in a.get('retrieval_audit') or []:
            d,q=set(r['donor_groups']),set(r['query_groups'])
            ok.append(len(d&q)==0 and not (d&ev) and not (q&ev))
        # retrieval query folds should partition the fit groups used for the head (the full fit set for final bundle)
        rows.append({'variant':v,'fold':k,'seed':s,'views':a['config']['views'],'robust':a['config']['robust'],'gate_alpha':ga.get('alpha'),
                     'fit_groups':len(fit),'eval_groups':len(ev),'gate_groups':len(gg),'checks_passed':all(ok),'n_checks':len(ok),'head_fit_s':a.get('fit_seconds')})
d=pd.DataFrame(rows);d.to_csv(R+'leakage_audit.csv',index=False)
print('all checks passed:',d.checks_passed.all(),'total checks',d.n_checks.sum())
full=d[d.variant=='Full']
print(full.pivot_table(index='fold',columns='seed',values='gate_alpha').round(3).to_string())
print('alpha summary over outer folds (Full):',full[full.fold!='final'].gate_alpha.describe().round(3).to_dict())
print('final alpha:',full[full.fold=='final'].gate_alpha.round(3).tolist())
print(full.groupby('fold')[['views','robust']].agg(lambda s:sorted(set(s))).to_string())
for v in ['Raw8','LinearSCM','SplineSCM','Derived17','RidgeAdapter','B1_B2_Retrieval','No_B4_Gate','B1_Composition','No_B1_Composition','No_B2_Retrieval','No_B3_Nonlinear','Full']:
    sel=[json.load(open(f'{P}{v}/fold_{k:02d}/tuning/selection.json'))['config'] for k in range(5)]+[json.load(open(f'{P}{v}/final/tuning/selection.json'))['config']]
    print(v,[f"{c['views']}{'R' if c['robust'] else 'S'}" for c in sel])
print('head fit seconds Full (outer folds):',full[full.fold!='final'].head_fit_s.describe().round(1).to_dict())
