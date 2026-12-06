import numpy as np, json, math
exec(open('mesh_ops.py').read())          # mesh, grad, lap, fspatial, zones (diag4 code, mesh from bundle7)
F = np.load(f'{CFD_ROOT}/meanflow_final/meanflow_final_20_40.npz'); G = np.load(f'{CFD_ROOT}/meanflow_fresh/meanflow_fresh_20_40.npz')
# 1. cell order check
d = np.abs(cc[:,0]-F['x']).max(), np.abs(cc[:,1]-F['z']).max(), np.abs(area-F['area']).max()/area.max()
print('cell-centre match (max |dx|, |dz|, rel darea):', d); assert d[0] < 1e-9 and d[1] < 1e-9 and d[2] < 1e-9
def gm(dc):
    t = np.linspace(0, 1, 400001)[:-1]; a = (np.cos(2*math.pi*t) - math.cos(math.pi*dc))/0.005
    return float(((0.5*(1+np.tanh(a/2)))*(1-math.exp(-dc/0.001))).mean()) if dc > 0 else 0.0
cases = {0.02:(F,'dc002'), 0.035:(G,'dc0035'), 0.05:(F,'dc005'), 0.06:(G,'dc006'), 0.075:(F,'dc0075'), 0.10:(F,'dc010')}
def fields(src, pre): return src[pre+'_Um'], src[pre+'_pm'], src[pre+'_R']
def momentum(Um, pm_, R, Fb):
    gu = grad(Um[:,0], 0.0); gw = grad(Um[:,1], 0.0); gp = grad(pm_)
    C = np.stack([Um[:,0]*gu[:,0]+Um[:,1]*gu[:,1], Um[:,0]*gw[:,0]+Um[:,1]*gw[:,1]], 1)
    V = NU*np.stack([lap(Um[:,0]), lap(Um[:,1])], 1)
    guu = grad(R[:,0], 0.0); guw = grad(R[:,1], 0.0); gww = grad(R[:,2], 0.0)
    D = np.stack([guu[:,0]+guw[:,1], guw[:,0]+gww[:,1]], 1)
    return C + gp - V + D - Fb, gu[:,0] + gw[:,1]
U0, p0, R0 = fields(F, 'base')
r0, c0 = momentum(U0, p0, R0, np.zeros((nc,2)))
# base gradients for S3 (wall: velocity and stresses Dirichlet 0, p zero-gradient; far field zero-gradient)
gq0 = np.stack([grad(U0[:,0],0.0), grad(U0[:,1],0.0), grad(p0), grad(R0[:,0],0.0), grad(R0[:,1],0.0), grad(R0[:,2],0.0)], 1)  # (nc, 6, 2)
zf = {k: F['zone_'+k].astype(bool) for k in ('footprint','bl','wake')}; zf['rest'] = ~(zf['footprint']|zf['bl']|zf['wake'])
inbox = (cc[:,0]>=-1)&(cc[:,0]<=2.5)&(cc[:,1]>=-1)&(cc[:,1]<=1)
f10 = gm(0.10)*fsp; S = float(np.sqrt((np.linalg.norm(f10,axis=1)[zf['footprint']]**2).mean()))
Sa = float(np.sqrt((area[zf['footprint']]*np.linalg.norm(f10,axis=1)[zf['footprint']]**2).sum()/area[zf['footprint']].sum()))
print(f'S = RMS |f(0.10)| over footprint cells: {S:.5f} (area-weighted {Sa:.5f}); gate_mean(0.10) {gm(0.10):.6f}')
out = {'S': S, 'S_area_weighted': Sa, 'gate_mean': {}, 'P1': {}}
for dc,(src,pre) in cases.items():
    U, p, R = fields(src, pre); r, c = momentum(U, p, R, gm(dc)*fsp)
    dr = r - r0; dc_ = c - c0           # difference-form residual = full residual(act) - full residual(base), exact (operators linear)
    rr = np.linalg.norm(dr, axis=1); row = {}
    for z, m in zf.items():
        mm = m & inbox if z == 'rest' else m
        row[z] = {'rms_r_over_S': float(np.sqrt((rr[mm]**2).mean())/S), 'rms_rc_over_S': float(np.sqrt((dc_[mm]**2).mean())/S),
                  'rms_f_over_S': float(np.sqrt(((gm(dc)*np.linalg.norm(fsp,axis=1))[mm]**2).mean())/S), 'n': int(mm.sum())}
    out['P1'][f'{dc:g}'] = row; out['gate_mean'][f'{dc:g}'] = gm(dc)
    if dc == 0.10: excl = rr > S; rexcl = rr
    print(f'DC {dc:g}: ' + ' | '.join(f"{z} r/S {v['rms_r_over_S']:.3f} rc/S {v['rms_rc_over_S']:.3f} f/S {v['rms_f_over_S']:.3f}" for z,v in row.items()))
out['excluded_cells'] = {'total': int(excl.sum()), **{z: int((excl&m).sum()) for z,m in zf.items()}, 'inbox': int((excl&inbox).sum())}
ew = np.where(excl)[0]; out['excluded_wall_distance_quantiles'] = [float(np.quantile(dw[ew], q)) for q in (0.1,0.5,0.9)] if len(ew) else []
print('excluded (|r_CFD(0.10)| > S):', out['excluded_cells'], 'wall-distance 10/50/90%:', out['excluded_wall_distance_quantiles'])
json.dump(out, open('s3_P1.json','w'), indent=1)
np.savez_compressed('s3_base_grad.npz', x=cc[:,0], z=cc[:,1], grad_q0=gq0, q0_order=np.array(['u','w','p','uu','uw','ww']),
                    f_spatial=fsp, A_nd=2.634, S=S, exclude_pde=excl, r_cfd_dc010=rexcl, wall_distance=dw,
                    base_residual_mom=r0, base_residual_cont=c0)
print('saved')
# scale of the CFD's own difference residual (for L_pde normalisation), DC 0.10, in-box cells, unweighted
U, p, R = fields(F, 'dc010'); r, c = momentum(U, p, R, gm(0.10)*fsp); dr = np.linalg.norm(r - r0, axis=1); dcn = c - c0
S_r = float(np.sqrt((dr[inbox]**2).mean())); S_rc = float(np.sqrt((dcn[inbox]**2).mean()))
print(f'S_r (RMS |r_CFD diff| in-box, DC 0.10) = {S_r:.5f} = {S_r/S:.2f} S;  S_rc = {S_rc:.5f}')
for z,m in zf.items(): print(f'  {z}: RMS r/S_r {np.sqrt((dr[m&inbox]**2).mean())/S_r:.2f}, rc/S_rc {np.sqrt((dcn[m&inbox]**2).mean())/S_rc:.2f}')
out['S_r'] = S_r; out['S_rc'] = S_rc; json.dump(out, open('s3_P1.json','w'), indent=1)
np.savez_compressed('s3_base_grad.npz', x=cc[:,0], z=cc[:,1], grad_q0=gq0, q0_order=np.array(['u','w','p','uu','uw','ww']),
                    f_spatial=fsp, A_nd=2.634, S=S, S_r=S_r, S_rc=S_rc, r_cfd_dc010=rexcl, wall_distance=dw,
                    base_residual_mom=r0, base_residual_cont=c0, inbox=inbox)
print('saved2')
