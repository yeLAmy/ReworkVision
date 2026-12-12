"""Folder inference for experimental orientation PatchCore or ROI EfficientAD.
Called only by shadow worker; operational ML decisions remain untouched.
"""
import json,time
from pathlib import Path
import bg_engine as e
from locate import parse_filename
from orientation_pc import OrientationModel
import efficient_ad as ea
import numpy as np

def run(model,requests,output,opt,progress,stop,model_kind,weights=''):
    start=time.monotonic();opt=e.checked_settings(opt);model=Path(model).resolve(strict=True);e.torch.set_num_threads(opt['threads']);errors=0
    if model_kind=='orientation':
        m=OrientationModel(model,weights,opt);identity={str(p.name):h for p,h in m.files.items()};mh=e.ds.sha(model/'queue_summary.json');frozen=lambda r:m.score(r,stop)
        def verify():m.verify();return e.ds.sha(model/'queue_summary.json')==mh
    elif model_kind=='efficientad':
        m,doc,cal=ea.load_model(model,opt['device']);files={p:e.ds.sha(p) for p in (model/'model.json',model/'validation_calibration.json',model/'efficientad.pt',model/'scores.csv')};mh=files[model/'model.json'];identity={p.name:h for p,h in files.items()}
        def frozen(r):
            selected=cal['orientation'][r['orientation']];method=selected['method'];s=m.score(r,doc,min(opt['batch'],4 if m.size=='small' else 2),stop)[method];t=selected['threshold'];return dict(score=s,method=method,threshold=t,roi='',flagged=s>=t)
        def verify():return all(e.ds.sha(p)==h for p,h in files.items())
    else:raise ValueError('Unknown experimental model kind')
    rows=json.loads(Path(requests).read_text(encoding='utf-8'));n=0
    with Path(output).open('x',encoding='utf-8') as f:
        for i,r in enumerate(rows):
            if stop():raise InterruptedError('Cancelled')
            e.guard();t=time.monotonic();rec={k:r[k] for k in ('path','sha256')}
            try:
                o=parse_filename(Path(r['path']))['filename_orientation'];r['orientation']=o
                z=frozen(r)
                # Match float32 comparison semantics exactly for orientation PatchCore.
                if model_kind=='orientation':z['score']=float(np.float32(z['score']));z['threshold']=float(np.float32(z['threshold']))
                rec.update(orientation=o,**z,error='')
            except InterruptedError:raise
            except Exception as exc:rec.update(error=str(exc));errors+=1
            rec['seconds']=time.monotonic()-t;f.write(json.dumps(rec,allow_nan=False)+'\n');f.flush();n+=1;progress(f'DL secondary {i+1}/{len(rows)}')
    if not verify():raise ValueError('Experimental model changed during run')
    return dict(status='complete',images=n,errors=errors,elapsed_seconds=time.monotonic()-start,model_sha256=mh,model_kind=model_kind,model_artifacts=identity,worker_runtime=e.runtime_id(),device=opt['device'],production_ready=False)
