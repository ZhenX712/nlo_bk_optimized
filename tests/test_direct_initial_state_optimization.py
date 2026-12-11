import importlib.util
from pathlib import Path
import torch

path=Path(__file__).resolve().parents[1]/'scripts/direct_initial_state_optimization.py'
spec=importlib.util.spec_from_file_location('direct_experiment',path)
experiment=importlib.util.module_from_spec(spec);spec.loader.exec_module(experiment)

def test_full_grid_logits_preserve_exact_input_and_boundaries():
    n=torch.tensor([0.,1e-18,.003,.21,.73,1.-1e-14,1.],dtype=torch.float64)
    model=experiment.FullGridLogits(n)
    assert torch.equal(model(),n)
    (model().square().sum()).backward()
    assert model.logits.dtype==torch.float64 and model.logits.numel()==n.numel()
    assert torch.isfinite(model.logits.grad).all()
    assert (model.logits.grad[model.active]!=0).all()
    assert (model.logits.grad[~model.active]==0).all()
    with torch.no_grad():model.logits.add_(.02)
    assert torch.equal(model()[~model.active],n[~model.active])
    assert ((model()>=0)&(model()<=1)).all()

def test_band_loss_includes_small_high_k_negative_values():
    obj=experiment.SpectralObjective.__new__(experiment.SpectralObjective)
    obj.k=torch.tensor([.01,.03,.08,.1,.3,.8,1.,3.,8.,10.,12.,18.,20.,40.,100.],dtype=torch.float64)
    obj.scale=(.01/(1+(obj.k/2).square()).square()).clamp_min(1e-9)
    obj.slope_scale=((obj.scale[:-1]+obj.scale[1:])*.5).clamp_min(1e-8)
    obj.bands=[(.01,.1),(.1,1.),(1.,10.),(10.,20.),(20.,100.0000001)]
    obj.config={'constraints':{'positive_floor':1e-12,'monotonicity_margin':0.}}
    s=(-obj.scale[None,:]).requires_grad_()
    loss,rows=obj.loss(s)
    assert loss>0 and all(row['negative_loss'][0]>=1 for row in rows)
    loss.backward();assert torch.isfinite(s.grad).all() and s.grad[0,-1]!=0

def test_real_physical_input_bundle_is_exact_and_hash_checked(tmp_path):
    import json,hashlib,shutil,pytest
    root=path.parents[1]/'results/experimental_gradient_optimization'
    bundle=tmp_path/'bundle';bundle.mkdir()
    meta=json.loads((root/'input_provenance.json').read_text())
    for name,key in (('physical_initial.csv','physical_csv_sha256'),('formal_momentum_grid.csv','momentum_csv_sha256')):
        shutil.copy2(root/name,bundle/name)
        meta[key]=hashlib.sha256((bundle/name).read_bytes()).hexdigest()
    (bundle/'input_provenance.json').write_text(json.dumps(meta))
    destination=tmp_path/'loaded';destination.mkdir()
    r,n,k,cfg,config=experiment.load_input(bundle,destination)
    import numpy as np
    expected=np.loadtxt(root/'physical_initial.csv',delimiter=',',skiprows=1)
    assert torch.equal(r.cpu(),torch.from_numpy(expected[:,0]))
    assert torch.equal(n.cpu(),torch.from_numpy(expected[:,1]))
    assert len(r)==571 and len(k)==8002 and cfg.C2==meta['C2']
    with (bundle/'physical_initial.csv').open('a') as stream:stream.write('\n')
    with pytest.raises(ValueError,match='hash mismatch'):
        experiment.load_input(bundle,destination)
