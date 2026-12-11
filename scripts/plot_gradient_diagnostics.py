"""Export the measured UV cut/roundoff decomposition as scientific figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
data=json.loads((root/'results/large_571_y2_mc100000.initial_rhs_diagnostics.json').read_text())
rows=sorted(data['sweeps'],key=lambda x:x['eps'])
eps=np.array([x['eps'] for x in rows],dtype=np.float64)
raw=np.array([abs(x['errors'][1]) for x in rows])
jump=np.array([abs(x['cut_jump_in_K2_direction']) for x in rows])
smooth=np.array([abs(x['K2_smooth_error']) for x in rows])
counts=np.array([x['changed_cut_masks'] for x in rows])
fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
ax.loglog(eps,raw,'o-',label='K2 total FD error',color='#2156a5')
ax.loglog(eps,np.where(jump>0,jump,np.nan),'s--',label='Measured cut-mask jump',color='#c66b15')
ax.loglog(eps,smooth,'^-',label='Smooth residual',color='#287d52')
ax.axhline(2e-6+5e-4*abs(data['analytic'][1]),ls=':',color='.4',label='RHS mixed tolerance')
ax.set(xlabel='Perturbation epsilon',ylabel='Absolute directional error',title='Same FP64 nodes and importance weights')
ax.grid(which='both',alpha=.18)
ax.legend(fontsize=8,loc='best')
bx.semilogx(eps,counts,'o-',color='#c66b15')
for x,y in zip(eps,counts):
    bx.annotate(str(y),(x,y),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
bx.set(xlabel='Perturbation epsilon',ylabel='Changed original CUDA cut decisions',
       title='Original mask is reevaluated at both perturbations')
bx.set_ylim(-100,max(counts)*1.15)
bx.grid(alpha=.18)
fig.suptitle('Initial RHS: 571 radial nodes, 100000 Sobol points, seed 22',fontsize=11)
for extension in ('png','svg'):
    fig.savefig(root/f'results/uv_cut_gradient_diagnostics.{extension}',dpi=180)
plt.close(fig)
print('Saved results/uv_cut_gradient_diagnostics.png and .svg')
