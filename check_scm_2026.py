"""Imports, checkpoint integrity and real forward passes before long training."""
import argparse, importlib, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scm_bootstrap
from scm_checkpoints import checkpoint
from scm_2026_models import TabSwiftResidual, AdvancedNeural, swift_checkpoint
from scm_2026_foundations import FoundationResidual

def check(device='cpu', forward=False, checkpoint_root='model_cache'):
    import torch
    for package in ['pandas','scipy','sklearn','xgboost','catboost','openpyxl','einops','einx','safetensors','huggingface_hub']:
        module=importlib.import_module(package)
        print(f'{package}: {getattr(module,"__version__","available")}',flush=True)
    print(f'Torch={torch.__version__}; CUDA={torch.cuda.is_available()}',flush=True)
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this Python environment. Check your CUDA PyTorch installation.')
    if device=='cuda': print('GPU: '+torch.cuda.get_device_name(0),flush=True)
    swift_checkpoint(Path(checkpoint_root)/'swift.ckpt')
    for key in ['tabicl','exaone','xiaomi','mitra']: checkpoint(key,checkpoint_root)
    if not forward: return []
    import benchmark as bm
    args=SimpleNamespace(data='data/scm_concrete.xlsx',features='augmented',metadata='',group_column='',folds=2)
    _,x,y,groups,_,_=bm.load_data(args)
    rng=np.random.default_rng(903)
    chosen=rng.choice(np.unique(groups),size=37,replace=False)
    ids=np.array([np.flatnonzero(groups==group)[0] for group in chosen])
    fit,query=ids[:32],ids[32:]
    models=[('SCM_TabSwift',TabSwiftResidual({'views':1},device=device,jobs=2,
                checkpoint=str(Path(checkpoint_root)/'swift.ckpt'))),
            *[(f'SCM_{key}',FoundationResidual(key,{'views':1},device=device,jobs=2,
                checkpoint_root=checkpoint_root)) for key in ['tabicl','exaone','xiaomi','mitra']],
            ('SCM_GuidedPLE',AdvancedNeural({'width':64,'d_embedding':8,'bin_trees':8},
                device=device,max_epochs=2,patience=2,jobs=2,architecture='ple'))]
    records=[]
    for name,model in models:
        start=time.monotonic()
        if isinstance(model,AdvancedNeural): model.fit(x[fit],y[fit],groups[fit])
        else: model.fit(x[fit],y[fit])
        pred=model.predict(x[query])
        assert pred.shape==(len(query),) and np.isfinite(pred).all(),name
        if not isinstance(model,AdvancedNeural):
            other=model.predict(x[query[::-1]])[::-1]
            solo=model.predict(x[query[:1]])
            np.testing.assert_allclose(pred,other,rtol=2e-4,atol=.01)
            np.testing.assert_allclose(pred[:1],solo,rtol=2e-4,atol=.01)
        record={'model':name,'finite_forward':True,'fit_rows':len(fit),'query_rows':len(query),
                'seconds':round(time.monotonic()-start,3),'device':device}
        print(json.dumps(record),flush=True);records.append(record)
        if hasattr(model,'_runtime_'): model._runtime_=None
    return records

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--forward',action='store_true')
    ap.add_argument('--checkpoint-root',default='model_cache')
    ap.add_argument('--report',default='')
    args=ap.parse_args()
    result=check(args.device,args.forward,args.checkpoint_root)
    if args.report:
        Path(args.report).parent.mkdir(parents=True,exist_ok=True)
        Path(args.report).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Checks passed.',flush=True)
