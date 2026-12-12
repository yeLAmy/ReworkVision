"""Frozen candidate and validation-only reproducibility. No production authorization."""
import csv, math, json, time
from pathlib import Path
import numpy as np
from comparison_checkpoint import atomic, bind, digest, read, lock
THRESHOLDS={'TOP':None,'BOTTOM':None}
REFERENCE_COUNT = None
DEFAULT_MARGIN=.0001
MANIFEST={'audit.json':'unavailable','sources.jsonl':'unavailable','patches.jsonl':'unavailable'}
def validate_margin(x):
    x=float(x)
    if not math.isfinite(x) or not 0<=x<=.01:raise ValueError('Safety margin must be between 0 and 0.01')
    return x

def effective_threshold(kind,threshold,margin):
    margin=validate_margin(margin)
    return float(np.float32(np.float32(threshold)-margin)) if kind=='orientation' else threshold

def freeze(doc,model,margin,output):
    if REFERENCE_COUNT is None: raise ValueError("Reference calibration excluded from this development copy")
    import recipe,default_recipe,model_registry36
    if recipe.digest(doc)!=default_recipe.FACTORY_DIGEST:raise ValueError('Load the unchanged factory XGBoost recipe before freezing')
    m=model_registry36.verify(model)
    if m['kind']!='orientation':raise ValueError('Orientation PatchCore required')
    if any(m['orientation'][o]['threshold']!=t for o,t in THRESHOLDS.items()):raise ValueError('Unexpected thresholds')
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if validate_margin(margin)!=DEFAULT_MARGIN:raise ValueError('Use the preselected 0.0001 candidate margin')
    from comparison_checkpoint import queue_hashes
    # Bind the selected model to the same original audited data.
    for ms in ('MS-01','MS-03'):
        if read(Path(m['folder'])/ms/'experiment_metadata.json')['manifest']!=MANIFEST:raise ValueError('Original validation manifest mismatch')
    engines={n:digest(Path(__file__).with_name(n)) for n in ('safety363.py','hybrid_resume36.py','hybrid_policy.py','orientation_pc.py','experimental_shadow.py','advanced.py','compact_inspection.py','roi_config.py','locate.py','patch_settings.py','bg_engine.py','experiment_engine.py','bg_preprocess.py','patchcore_worker.py','spatial_benchmark.py','roi_patches.py','learning.py','classification.py','score_details.py','hardware_policy.py')}
    cfg=dict(schema=1,recipe_sha256=recipe.digest(doc),model_id=m['id'],model_files=m['files'],orientation=m['orientation'],safety_margin=margin,effective_thresholds={o:effective_threshold('orientation',t,margin) for o,t in THRESHOLDS.items()},baseline={'mode':'ML Only','thresholds':[.18,.9]},hybrid={'mode':'Hybrid Selective','lower':.05,'upper':.90,'preserve_ml_rejections':True,'device':'cpu'},validation_manifest=MANIFEST,engine=engines,recipe_runtime=recipe.engine(),production_ready=False,test_executed=False)
    with lock(out/'freeze.lock'):
        bind(out/'candidate_recipe.json',doc);bind(out/'candidate_config.json',cfg)
    return cfg

def ident(r):return (r['sha256'],r['cell_id'].upper(),r['orientation'],r.get('actual',r.get('label')))
def reference(model):
    from model_registry36 import verify
    m=verify(model);root=Path(m['folder']);old={}
    for o,ms,method in [('TOP','MS-01','mean'),('BOTTOM','MS-03','top5pct_mean')]:
        with (root/ms/'MB-01_scores.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['orientation']!=o:continue
                k=ident(r)
                if k in old:raise ValueError('Duplicate archived validation identity')
                old[k]=float(np.float32(float(r[method])))
    return old

def evaluate(reference_scores,rows,margin):
    if REFERENCE_COUNT is None: raise ValueError("Reference calibration excluded from this development copy")
    if len(rows)!=len(reference_scores) or {ident(r) for r in rows}!=set(reference_scores):raise ValueError('Validation identity mismatch')
    margin=validate_margin(margin);report=[]
    for r in rows:
        k=ident(r);a=reference_scores[k];b=r.get('score');error=r.get('error','');t=THRESHOLDS[k[2]];nom=float(np.float32(t));eff=effective_threshold('orientation',t,margin)
        valid=not error and b is not None and math.isfinite(float(b));b=float(np.float32(float(b))) if valid else None
        report.append(dict(sha256=k[0],cell_id=k[1],orientation=k[2],actual=k[3],reference=a,current=b,delta=b-a if valid else None,nominal_threshold=nom,effective_threshold=eff,original_flagged=a>=nom,current_flagged=not valid or b>=nom,reference_margin_flagged=a>=eff,margin_flagged=not valid or b>=eff,error=error or ('' if valid else 'Invalid score')))
    summary={'images':len(report),'max_abs_delta':max((abs(r['delta']) for r in report if r['delta'] is not None),default=None),'decision_changes':sum(r['original_flagged']!=r['current_flagged'] for r in report),'margin_decision_changes':sum(r['reference_margin_flagged']!=r['margin_flagged'] for r in report),'underkill_before':sum(r['actual']=='NG' and not r['current_flagged'] for r in report),'underkill_after':sum(r['actual']=='NG' and not r['margin_flagged'] for r in report),'ok_accepted_after':sum(r['actual']=='OK' and not r['margin_flagged'] for r in report),'errors':sum(bool(r['error']) for r in report),'safety_margin':margin,'production_ready':False}
    summary['within_margin']=summary['max_abs_delta'] is not None and summary['max_abs_delta']<=margin and not summary['errors'];return report,summary

def run_repro(manifest,model,python,device,threads,batch,output,margin,progress,stop,dataset_root=None):
    if REFERENCE_COUNT is None: raise ValueError("Reference calibration excluded from this development copy")
    import dl_jobs,model_registry36
    from patch_verify import records
    from locate import parse_filename
    m=model_registry36.verify(model)
    if m['kind']!='orientation' or device not in ('cpu','cuda'):raise ValueError('Select orientation model and explicit CPU/CUDA device')
    root=Path(manifest).resolve(strict=True);mid={n:digest(root/n) for n in MANIFEST}
    if mid!=MANIFEST:raise ValueError('Use the original audited Validation manifest only')
    audit=read(root/'audit.json');out=Path(output).resolve()
    if any(out.is_relative_to(Path(p).resolve()) for p in [root,*audit['folders'].values(),m['folder'],*([dataset_root] if dataset_root else [])]):raise ValueError('Output must be outside model and dataset directories')
    old=reference(m);val=[]
    for r in records(root/'sources.jsonl'):
        if r.get('duplicate') or r.get('exclusion') or r['split']!='validation':continue
        k=ident(r)
        if dataset_root:
            from workspace364 import resolve_audit_source
            p=resolve_audit_source(dataset_root,r)
        else:
            p=Path(r['path']).resolve(strict=True)
            if p.parent!=Path(audit['folders']['validation_'+r['label'].lower()]).resolve(strict=True):raise ValueError('Validation source folder mismatch')
        meta=parse_filename(p)
        if meta['cell_id'].upper()!=k[1] or meta['filename_orientation']!=k[2] or digest(p)!=k[0]:raise ValueError('Validation image identity mismatch')
        val.append({**r,'path':str(p)})
    if len(val)!=REFERENCE_COUNT or len(old)!=REFERENCE_COUNT or set(map(ident,val))!=set(old):raise ValueError('Local reference validation images required')
    out.mkdir(parents=True,exist_ok=False);rows=[];start=time.monotonic();margin=validate_margin(margin)
    # Use existing external worker, without retraining or loading Test image bytes.
    req=out/'requests.json';res=out/'worker_rows.jsonl';atomic(req,[{'path':r['path'],'sha256':r['sha256']} for r in val])
    job=dict(action='hybrid_shadow',model=m['folder'],model_kind='orientation',weights=m['weights'],requests=str(req),output=str(res),opt=dict(threads=threads,batch=batch,device=device,allow_runtime_transition=True))
    status=dl_jobs.run(python,job,progress,stop)
    if status.get('status')!='complete':raise RuntimeError('Reproducibility worker did not complete: '+str(status))
    if status.get('resolved_device')!=device or status.get('model_sha256')!=m['files']['queue_summary.json']:raise ValueError('Worker device or model mismatch')
    model_registry36.verify(m)
    result=[json.loads(x) for x in res.read_text(encoding='utf-8').splitlines()]
    if len(result)!=len(val):raise ValueError('Incomplete worker result')
    for r,z in zip(val,result):
        if z['sha256']!=r['sha256'] or z['path']!=r['path'] or digest(r['path'])!=r['sha256'] or (not z.get('error') and z.get('orientation')!=r['orientation']):raise ValueError('Worker row identity mismatch')
        rows.append({**r,'score':z.get('score'),'error':z.get('error','')})
    report,summary=evaluate(old,rows,margin);summary.update(device=device,worker=status,elapsed_seconds=time.monotonic()-start,model_id=m['id'],manifest=mid,reference='Original queue validation scores',test_executed=False)
    with (out/'reproducibility.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
    atomic(out/'reproducibility_summary.json',summary);return summary
