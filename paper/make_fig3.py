"""Fig. 3 restyled from the training workflow's fig3_data.json (values unchanged)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':0.6,'xtick.direction':'in','ytick.direction':'in','legend.frameon':False})
D=json.load(open('figs/fig3_data.json')); dc=np.array(D['dc']); C=D['curves']
sty={'AF-PINN':dict(ls=':',c='k',lw=1.1),'CF-PINN':dict(ls='-',c='k',lw=1.0),'CF-PINN-L':dict(ls='--',c='k',lw=1.0),
     'CF-DON-L':dict(ls='-',c='0.55',lw=1.4),'QF6':dict(ls='-.',c='0.4',lw=1.0)}
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))
for a,q,yl in zip(ax,['Cd_wake15','Cl_p'],[r'$\Delta C_{D,w}(1.5)\times10^{3}$',r'$\Delta C_{L,p}\times10^{3}$']):
    for d,col,lab in ((0.035,'0.90','T1'),(0.06,'0.90','T1'),(0.0275,'0.80','T2'),(0.085,'0.80','T2')):
        a.axvspan(d-0.0012,d+0.0012,color=col,lw=0,zorder=0)
    for k,s in sty.items(): a.plot(dc,np.array(C[k][q])*1e3,label=k,**s)
    for p in D['cfd']:
        if p['dc']==0: continue
        tr=p['role']!='T2'
        a.errorbar(p['dc'],p[q]['delta']*1e3,yerr=2e3*p[q]['SE'],fmt='o',ms=4,color='k',mfc='k' if tr else 'white',capsize=2,lw=0.8,zorder=5,
                   label=None)
    a.set_xlabel('duty cycle DC'); a.set_ylabel(yl); a.set_xlim(-0.002,0.102)
ax[0].errorbar([],[],yerr=[],fmt='o',ms=4,color='k',mfc='k',label='CFD, CF training'); ax[0].errorbar([],[],yerr=[],fmt='o',ms=4,color='k',mfc='white',label='CFD, T2')
ax[0].legend(fontsize=7,loc='lower left')
for a,t in zip(ax,'ab'):
    a.set_title(f'({t})',loc='left',fontsize=9)
    yl=a.get_ylim(); 
    for d,lab in ((0.035,'T1'),(0.06,'T1'),(0.0275,'T2'),(0.085,'T2')): a.text(d,yl[1],lab,ha='center',va='bottom',fontsize=6.5)
fig.tight_layout(); fig.savefig('figs/fig_sweep_models.pdf'); fig.savefig('figs/fig_sweep_models.png',dpi=200)
