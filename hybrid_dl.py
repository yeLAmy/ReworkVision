"""Isolated Torch worker for folder shadow scoring. No audited split access required."""
import csv,time,json,math
from pathlib import Path
from collections import Counter
import bg_engine as e
from bg_benchmark import TrackingExtractor,parse_filename
from spatial_benchmark import measure

def run(model,requests,output,opt,progress,stop):
    start=time.monotonic();opt=e.checked_settings(opt);model=Path(model);doc,banks,original=e.load_model(model,opt)
    if doc['preprocessing']['preset']!='BG-03':raise ValueError('Select the BG-03 model')
    ext=TrackingExtractor(original);audit={k:doc[k] for k in ('config','settings')};profile=Counter();mh=e.ds.sha(model/'model.json')
    rows=json.loads(Path(requests).read_text(encoding='utf-8'));out=Path(output);n=0;errors=0
    with out.open('x',encoding='utf-8') as f:
        for i,r in enumerate(rows):
            if stop():raise InterruptedError('Cancelled; partial DL results retained')
            e.guard();t=time.monotonic();rec={'path':r['path'],'sha256':r['sha256']}
            try:
                meta=parse_filename(Path(r['path']));o=meta['filename_orientation'];r['orientation']=o
                s=measure(r,audit,ext,banks,opt,stop,profile=profile);method='border75_top5' if o=='TOP' else 'p99';g=max(s,key=lambda g:s[g][method]);rec.update(orientation=o,score=s[g][method],method=method,roi=g,error='')
            except InterruptedError:raise
            except Exception as exc:rec.update(error=str(exc));errors+=1
            rec['seconds']=time.monotonic()-t;f.write(json.dumps(rec,allow_nan=False)+'\n');f.flush();n+=1;progress(f'DL secondary {i+1}/{len(rows)}')
    if e.ds.sha(model/'model.json')!=mh or e.ds.sha(model/'banks.npz')!=doc['bank_sha256'] or e.ds.sha(model/'resnet18.pth')!=doc['weight_sha256']:raise ValueError('Model changed during run')
    return dict(status='complete',images=n,errors=errors,model_sha256=mh,elapsed_seconds=time.monotonic()-start,profile_seconds=dict(profile),model_runtime=doc['runtime'],worker_runtime=e.runtime_id(),runtime_transition=doc['runtime']!=e.runtime_id(),device=ext.device)
