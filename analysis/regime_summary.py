"""Composition of the high-SCM and high water-to-binder regime holdouts and their RMSE; dosage-noise summary (Table 7, Figure 6)."""
import json,numpy as np,pandas as pd
from common import paths
_p=paths(__doc__);G=str(_p.xcrg/'regime')+'/'
x=pd.read_excel(_p.data,header=1);x.columns=['mix','C','W','CA','FAg','FA','SF','GG','SP','y']
B=x.C+x.FA+x.SF+x.GG;x['B']=B;x['wb']=x.W/B;x['scm']=(x.FA+x.SF+x.GG)/B
for r in ['high_scm','high_water_binder']:
    m=json.load(open(G+r+'/membership.json'));tr,te=np.array(m['train_ids']),np.array(m['heldout_ids'])
    print(r,'threshold',round(m['feature_threshold'],4),'train',len(tr),'held',len(te))
    for nm,ids in [('train',tr),('held',te)]:
        z=x.iloc[ids]
        print(' ',nm,'scm/B q:',z.scm.quantile([0,.5,1]).round(3).tolist(),'w/b q:',z.wb.quantile([0,.5,1]).round(3).tolist(),
              'y mean/sd',round(z.y.mean(),1),round(z.y.std(),1),'FA>0',round((z.FA>0).mean(),2),'SF>0',round((z.SF>0).mean(),2),'GG>0',round((z.GG>0).mean(),2),'n SCM types mean',round(((z[['FA','SF','GG']]>0).sum(1)).mean(),2))
print(pd.read_csv(G+'regime_seed_metrics.csv').groupby(['regime','variant']).rmse.agg(['mean','std']).round(3))
rb=pd.read_csv(_p.xcrg/'robustness'/'measurement_noise_metrics.csv')
print(rb.groupby(['variant','multiplicative_input_noise_sd'])[['rmse','mean_abs_prediction_shift_mpa']].mean().round(3).loc[['Full','Raw8','LinearSCM','No_B4_Gate']])
