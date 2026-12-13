"""Group conformal coverage with cluster-bootstrap and Clopper-Pearson intervals, and the constant-width reference (Table 14)."""
import numpy as np,pandas as pd
from common import paths
_p=paths(__doc__);U=str(_p.xcrg/'uncertainty')+'/';R=str(_p.tables)+'/'
from scipy.stats import beta,norm
def cp(k,n,a=.05):return (beta.ppf(a/2,k,n-k+1) if k>0 else 0.,beta.ppf(1-a/2,k+1,n-k) if k<n else 1.)
def gq(scores,groups,alpha):
    m=pd.Series(scores).groupby(np.asarray(groups)).max().to_numpy();n=len(m);o=int(np.ceil((n+1)*(1-alpha)))
    return np.sort(m)[o-1],n
cal=pd.read_csv(U+'calibration_predictions.csv');t=pd.read_csv(U+'test_intervals.csv')
y=t.actual_mpa.to_numpy();p=t.predicted_mpa.to_numpy();g=t.group.to_numpy()
rng=np.random.default_rng(2026);ug,inv=np.unique(g,return_inverse=True)
B=np.array([np.bincount(rng.integers(0,len(ug),len(ug)),minlength=len(ug)) for _ in range(5000)])[:,inv]
def winkler(lo,hi,y,a):return (hi-lo)+(2/a)*(lo-y)*(y<lo)+(2/a)*(y-hi)*(y>hi)
rows=[]
for a in [.1,.05]:
    L=int(round((1-a)*100))
    # adaptive (reported)
    lo_a,hi_a=t[f'lower_{L}_mpa'].to_numpy(),t[f'upper_{L}_mpa'].to_numpy()
    # constant-width group conformal from same calibration predictions
    q,ng=gq(np.abs(cal.actual_mpa-cal.predicted_mpa),cal.group,a)
    lo_c,hi_c=p-q,p+q
    for name,lo,hi in [('adaptive (reported)',lo_a,hi_a),('constant-width',lo_c,hi_c)]:
        cov=(y>=lo)&(y<=hi);w=hi-lo
        for sub,mask in [('all',np.ones(len(y),bool)),('in_domain',t.in_domain.values),('out_of_domain',~t.in_domain.values)]:
            gg=np.unique(g[mask]);gc=np.array([cov[mask&(g==k)].all() for k in gg])
            rc=cov[mask].mean()
            # record-coverage CI: group cluster bootstrap
            Wm=B*mask;rcb=(Wm@cov)/np.maximum(Wm.sum(1),1)
            rows.append({'nominal':1-a,'method':name,'subset':sub,'n':int(mask.sum()),'groups':len(gg),
              'record_cov':rc,'record_ci_low':np.quantile(rcb,.025),'record_ci_high':np.quantile(rcb,.975),
              'group_cov':gc.mean(),'group_ci_low':cp(gc.sum(),len(gc))[0],'group_ci_high':cp(gc.sum(),len(gc))[1],
              'mean_width':w[mask].mean(),'median_width':np.median(w[mask]),'min_width':w[mask].min(),'max_width':w[mask].max(),
              'winkler':winkler(lo,hi,y,a)[mask].mean(),'neg_lower':int((lo[mask]<0).sum()),'const_q_mpa':q if name=='constant-width' else np.nan,'cal_groups':ng})
o=pd.DataFrame(rows);o.to_csv(R+'conformal_coverage.csv',index=False)
print(o.round(3).to_string(index=False))
# check reproduction
print('reported 90 widths', (t.upper_90_mpa-t.lower_90_mpa).mean())
# width vs error correlation (adaptivity)
from scipy.stats import spearmanr
w=t.upper_90_mpa-t.lower_90_mpa;print('Spearman width vs |err|',spearmanr(w,np.abs(y-p)))
