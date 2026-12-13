"""Descriptive statistics of the eight dosages and strength, and of repeated composition groups (Table 2)."""
import numpy as np,pandas as pd
from common import paths
P=paths(__doc__);R=str(P.tables)+'/'
sm=pd.read_csv(P.base/'split_membership.csv').sort_values('row_index').reset_index(drop=True)
x=pd.read_excel(P.data,header=1);x.columns=['mix_id','cement','water','coarse_aggregate','fine_aggregate','fly_ash','silica_fume','ggbfs','superplasticizer','strength_mpa']
assert (sm.excel_row.values==np.arange(len(x))+3).all()
sm=pd.concat([sm,x],axis=1)
# verify groups = exact recipes
chk=pd.factorize(pd.MultiIndex.from_frame(x.iloc[:,1:9]),sort=True)[0];assert (chk==sm.group.values).all()
cols=['cement','water','coarse_aggregate','fine_aggregate','fly_ash','silica_fume','ggbfs','superplasticizer','strength_mpa']
print(sm.columns.tolist()); print(sm.partition.value_counts())
rows=[]
for c in cols:
    v=sm[c]
    rows.append({'variable':c,'n':v.notna().sum(),'missing':v.isna().sum(),'zeros':int((v==0).sum()),'min':v.min(),'q1':v.quantile(.25),'median':v.median(),'q3':v.quantile(.75),'max':v.max(),'mean':v.mean(),'sd':v.std()})
d=pd.DataFrame(rows);d.to_csv(R+'descriptive_statistics.csv',index=False);print(d.round(2).to_string(index=False))
# derived
B=sm.cement+sm.fly_ash+sm.silica_fume+sm.ggbfs
der=pd.DataFrame({'total_binder':B,'w_b':sm.water/B,'scm_b':(B-sm.cement)/B})
print(der.describe(percentiles=[.25,.5,.75]).round(3).to_string())
g=sm.groupby('group')
size=g.size();rep=size[size>1]
print('groups',len(size),'repeated groups',len(rep),'records in repeated',rep.sum(),'size dist',rep.value_counts().to_dict())
st=g.strength_mpa.agg(['size','mean','std','min','max']);st=st[st['size']>1]
st['range']=st['max']-st['min'];st['cv_pct']=100*st['std']/st['mean']
st.to_csv(R+'repeated_groups.csv')
print(st[['std','range','cv_pct']].describe(percentiles=[.25,.5,.75,.9]).round(3).to_string())
print('identical strength within group:',int((st['range']==0).sum()))
# pooled within-group SD
w=sm[sm.group.isin(st.index)]
pooled=np.sqrt(((w.strength_mpa-w.groupby('group').strength_mpa.transform('mean'))**2).sum()/(len(w)-len(st)))
print('pooled within-group SD',round(pooled,3))
# repeated groups by partition
print(sm[sm.group.isin(st.index)].groupby('partition').group.nunique())
# do mix ids differ within groups
mm=w.groupby('group').mix_id.apply(lambda s:' | '.join(map(str,s)))
print(mm.head(15).to_string())
