"""Phase 3.2 read-only experimental PatchCore queue loader and scoring."""
import json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import bg_engine as e
from experiment_engine import FineExtractor, PRESETS, METHODS
from bg_benchmark import stats

SELECT={'TOP':('MS-01','MB-01','mean',None), 'BOTTOM':('MS-03','MB-01','top5pct_mean',None)}
class OrientationModel:
    def __init__(self,root,weights,opt,manifest_id=None):
        if None in [v[-1] for v in SELECT.values()]: raise ValueError("Reference calibration excluded from this development copy")
        self.root=Path(root).resolve(strict=True);self.weights=Path(weights).resolve(strict=True);self.opt=e.checked_settings(opt);self.models={};self.files={}
        summary=json.loads((self.root/'queue_summary.json').read_text(encoding='utf-8'))
        if summary.get('status')!='complete':raise ValueError('Completed experiment queue required')
        for o,(preset,bank,method,t) in SELECT.items():
            sub=self.root/preset;meta_path=sub/'experiment_metadata.json';done_path=sub/'complete.json';bank_path=sub/(bank+'_banks.npz');score_path=sub/(bank+'_scores.csv')
            doc=json.loads(meta_path.read_text(encoding='utf-8'));done=json.loads(done_path.read_text(encoding='utf-8'))
            for p in (meta_path,bank_path,score_path):
                h=e.ds.sha(p)
                if h!=done['artifacts'].get(p.name):raise ValueError('Experiment artifact hash mismatch: '+p.name)
                self.files[p]=h
            self.files[done_path]=e.ds.sha(done_path)
            rec=next(r for r in done['results'] if r['bank']==bank and r['preset']==preset);sel=rec['orientation'][o]
            if sel['method']!=method or float(sel['threshold'])!=t:raise ValueError('Unexpected frozen orientation calibration')
            tile,layers=PRESETS[preset];s=doc['settings'];dim=sum({'layer1':64,'layer2':128,'layer3':256}[k] for k in layers)
            if doc['preset']!=preset or doc['layers']!=list(layers) or s['tile']!=tile or s['overlap']!=tile//4 or s['overrides'] or s['orientation']!='filename' or doc['preprocessing']!=e.bg.config('BG-03',32):raise ValueError('Unexpected feature configuration')
            if doc['config']!=e.roi_config.config(doc['config']['active_rois'],doc['config']['merge_corners']):raise ValueError('ROI engine mismatch')
            if doc['weights_sha256']!=e.ds.sha(self.weights) or (manifest_id is not None and doc['manifest']!=manifest_id):raise ValueError('Weights or manifest mismatch')
            if bank_path.stat().st_size>64*2**20 or doc['bank_sha256'][bank]!=self.files[bank_path]:raise ValueError('Invalid bank')
            with np.load(bank_path,allow_pickle=False) as z:
                keys={d+'_'+g for d in ('TOP','BOTTOM') for g in s['groups']}
                if set(z.files)!=keys:raise ValueError('Bank keys mismatch')
                banks={k:z[k].copy() for k in keys if k.startswith(o+'_')}
            if any(v.dtype!=np.float32 or v.shape!=(512,dim) or not np.isfinite(v).all() for v in banks.values()):raise ValueError('Bank shape or dtype mismatch')
            self.models[o]=(doc,banks,FineExtractor(self.weights,self.opt,doc['preprocessing'],layers),method,t)
        self.files[self.weights]=e.ds.sha(self.weights)
    def verify(self):
        if any(e.ds.sha(p)!=h for p,h in self.files.items()):raise ValueError('Model files changed during scoring')
    def score(self,row,stop):
        o=row['orientation'];doc,banks,ext,method,t=self.models[o];groups=defaultdict(list);ext.pending.clear()
        for g,v in e.batches(row,doc,ext,self.opt['batch'],stop):
            p,valid=ext.pending.pop(0);ys,xs=np.nonzero(valid);edge=(ys==0)|(xs==0)|(ys==valid.shape[0]-1)|(xs==valid.shape[1]-1)
            groups[g].append((e.nearest(v,banks[o+'_'+g]),edge))
        result={}
        for g,parts in groups.items():
            d=np.concatenate([p[0] for p in parts]);edge=np.concatenate([p[1] for p in parts]);s=stats(d);w=stats(d*np.where(edge,.75,1).astype(np.float32));s.update(border75_top5=w['top5pct_mean'],border75_p99=w['p99']);result[g]=s[method]
        g=max(result,key=result.get);score=float(result[g]);return dict(score=score,method=method,threshold=t,roi=g,flagged=bool(np.float32(score)>=np.float32(t)))
