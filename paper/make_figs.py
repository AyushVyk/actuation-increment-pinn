"""Figures from CFD data only (no model outputs). Sources: cfd_table.json (built from the reference jsons), meanflow npz files."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':0.6,'xtick.direction':'in','ytick.direction':'in','legend.frameon':False})
T=json.load(open('cfd_table.json')); dcs=sorted(float(k) for k in T['cases'])
g=lambda q,f='d':np.array([T['cases'][f'{d:g}'][q][f] for d in dcs])
fig,ax=plt.subplots(1,3,figsize=(7.0,2.4)); x=np.array([0]+dcs)
def pl(a,q,lab,mk,c):
    a.errorbar(x,np.r_[0,g(q)]*1e3,yerr=np.r_[0,g(q,'SE')]*2e3,fmt=mk+'-',color=c,ms=3.5,lw=0.9,capsize=2,label=lab,mfc=c if mk=='o' else 'white')
pl(ax[0],'Cd_wake15',r'$\Delta C_{D,w}(1.5)$','o','k'); pl(ax[0],'Cd_wake20',r'$\Delta C_{D,w}(2.0)$','s','0.45')
pl(ax[1],'net',r'$\Delta C_{D,\mathrm{net}}$','o','k'); pl(ax[1],'Cd_p',r'$\Delta C_{D,p}$','s','0.45'); pl(ax[1],'Cd_f',r'$\Delta C_{D,f}$','^','0.65')
pl(ax[2],'Cl_p',r'$\Delta C_{L,p}$','o','k')
for a,tag in zip(ax,'abc'):
    a.set_xlabel('duty cycle DC'); a.set_ylabel(r'change $\times 10^{3}$'); a.axhline(0,color='0.8',lw=0.5,zorder=0); a.legend(fontsize=7,loc='lower left' if tag!='c' else 'upper left')
    a.set_title(f'({tag})',loc='left',fontsize=9)
    for d in (0.0275,0.085): a.axvline(d,color='0.85',lw=3,zorder=-1)
fig.tight_layout(); fig.savefig('figs/fig_sweep.pdf'); fig.savefig('figs/fig_sweep.png',dpi=200)
