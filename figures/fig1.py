"""Figure 1: composition of the dataset (requires data/scm_concrete.xlsx and the split membership)."""
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':17,'axes.labelsize':19,'xtick.labelsize':16,'ytick.labelsize':16,'pdf.fonttype':42})
from pathlib import Path
S=str(Path(__file__).resolve().parents[1])+'/'
x=pd.read_excel(S+'data/scm_concrete.xlsx',header=1);x.columns=['mix','C','W','CA','FAg','FA','SF','GG','SP','y']
sm=pd.read_csv(S+'outputs/scm_2026_nomamba/split_membership.csv').sort_values('row_index')
hold=(sm.partition=='test').to_numpy()
B=x.C+x.FA+x.SF+x.GG;wb=x.W/B;scm=(x.FA+x.SF+x.GG)/B;nt=(x[['FA','SF','GG']]>0).sum(axis=1)
fig=plt.figure(figsize=(20,16.7),dpi=300)
cols=['#2c3e5a','#0b5ed7','#0b8a64','#8a3fc2']
boxes=[(0.012,0.515,0.465,0.47),(0.522,0.515,0.465,0.47),(0.012,0.015,0.465,0.47),(0.522,0.015,0.465,0.47)]
titles=['(a) Binder composition','(b) Water-to-binder ratio','(c) Binder dosage','(d) SCM types']
for (l,b,w,h),c,t in zip(boxes,cols,titles):
    fig.patches.append(FancyBboxPatch((l,b),w,h,boxstyle='round,pad=0,rounding_size=0.008',transform=fig.transFigure,fill=False,ec=c,lw=2.6))
    fig.patches.append(plt.Rectangle((l+0.002,b+0.01),0.004,h-0.02,transform=fig.transFigure,color=c))
    fig.text(l+0.025,b+h-0.045,t,fontsize=24,fontweight='bold',color='#1b2735')
# (a) ternary
ax=fig.add_axes([0.04,0.56,0.36,0.36]);ax.set_aspect('equal');ax.axis('off')
tri=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2]])
for k in range(1,5):
    f=k/5
    for a,b2 in [((f,0),(f/2+0, f*np.sqrt(3)/2*0+0)),]:pass
for i in range(1,5):
    f=i/5
    ax.plot([f/2,1-f/2],[f*np.sqrt(3)/2]*2,color='#e3e8ee',lw=1)
    ax.plot([f,f/2+.5*0+ (1-f)*0.5+f*0],[0,0],alpha=0)
    ax.plot([f,(1+f)/2],[0,(1-f)*np.sqrt(3)/2],color='#e3e8ee',lw=1)
    ax.plot([f,f/2],[0,f*np.sqrt(3)/2],color='#e3e8ee',lw=1)
ax.add_patch(Polygon(tri,fill=False,ec='#2c3e5a',lw=2.4))
fc=x.C/B;ff=x.FA/B;fs=(x.SF+x.GG)/B
px=ff+fs/2;py=fs*np.sqrt(3)/2
sc=ax.scatter(px[~hold],py[~hold],c=x.y[~hold],cmap='Purples',vmin=0,vmax=130,s=38,ec='#3a3a5a',lw=.3,alpha=.85)
ax.scatter(px[hold],py[hold],c=x.y[hold],cmap='Purples',vmin=0,vmax=130,s=80,marker='^',ec='#202030',lw=.8)
ax.text(-.04,-.06,'Cement',ha='center',va='top',fontsize=19);ax.text(1.04,-.06,'Fly ash',ha='center',va='top',fontsize=19)
ax.text(.5,np.sqrt(3)/2+.04,'Silica fume + GGBFS',ha='center',va='bottom',fontsize=19)
ax.set_xlim(-.12,1.12);ax.set_ylim(-.12,1.0)
cb=fig.add_axes([0.418,0.6,0.012,0.28]);plt.colorbar(sc,cax=cb).set_label('Strength (MPa)',fontsize=17)
def scat(rect,xv,xl,xlim,loc='upper right'):
    a=fig.add_axes(rect)
    s1=a.scatter(xv[~hold],x.y[~hold],c=scm[~hold],cmap='Blues',vmin=0,vmax=1,s=40,ec='#2a3a50',lw=.3,alpha=.85,label='Development')
    a.scatter(xv[hold],x.y[hold],c=scm[hold],cmap='Blues',vmin=0,vmax=1,s=85,marker='^',ec='#101820',lw=.8,label='Holdout')
    a.set_xlabel(xl);a.set_ylabel('Strength (MPa)');a.set_ylim(0,130);a.set_xlim(*xlim);a.grid(color='#e3e8ee');a.set_axisbelow(True)
    for s in ['top','right']:a.spines[s].set_visible(False)
    lg=a.legend(loc=loc,frameon=False,fontsize=17)
    for h in lg.legend_handles:h.set_color('#55657a')
    return s1
s1=scat([0.6,0.6,0.30,0.30],wb,'Water-to-binder ratio',(0.12,0.95))
cb=fig.add_axes([0.918,0.6,0.012,0.28]);plt.colorbar(s1,cax=cb).set_label('SCM / binder',fontsize=17)
s2=scat([0.09,0.1,0.30,0.30],B,'Total binder (kg m$^{-3}$)',(150,820),'upper left')
cb=fig.add_axes([0.408,0.1,0.012,0.28]);plt.colorbar(s2,cax=cb).set_label('SCM / binder',fontsize=17)
a=fig.add_axes([0.6,0.1,0.35,0.30])
data=[x.y[nt==k].to_numpy() for k in [1,2,3]];vc=['#7ea6ea','#5fc0a0','#b48ad8']
vp=a.violinplot(data,positions=[1,2,3],showextrema=False,widths=.75)
for b2,c in zip(vp['bodies'],vc):b2.set_facecolor(c);b2.set_alpha(.45);b2.set_edgecolor(c)
a.boxplot(data,positions=[1,2,3],widths=.18,showfliers=False,medianprops=dict(color='#1b2735',lw=2),boxprops=dict(lw=1.8),whiskerprops=dict(lw=1.8),capprops=dict(lw=1.8))
for k,dd in zip([1,2,3],data):a.text(k,127,f'n = {len(dd)}',ha='center',fontsize=17,color='#44546a')
a.set_xticks([1,2,3]);a.set_xlabel('Number of SCM types');a.set_ylabel('Strength (MPa)');a.set_ylim(0,135);a.grid(axis='y',color='#e3e8ee');a.set_axisbelow(True)
for s in ['top','right']:a.spines[s].set_visible(False)
fig.savefig('Figure1.png',dpi=300);print('saved')
