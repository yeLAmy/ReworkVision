"""Read-only ML primary / isolated DL secondary folder experiment."""
import csv,json,time,hashlib,shutil
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import compact_inspection as compact,run_checkpoint,advanced,recipe,dl_jobs
import psutil
from hybrid_policy import *

def run(folder,output,doc,python,model,mode,lower,upper,top,bottom,threads,batch,limit,progress,stop,copy_disagreements=False,device="cpu",allow_runtime_transition=False,selected_paths=None,auto_export=False,model_kind="bg03",weights=""):
    start=time.monotonic();root=Path(folder).resolve(strict=True);out=Path(output).resolve();model=Path(model).resolve();state=run_checkpoint.phase_state(doc)
    if state['settings']['mode']!='advanced_only' or state['settings']['model_type']!='xgb' or not state.get('model') or doc['settings']['mode']!='filename':raise ValueError('Load compatible Advanced Only / XGBoost recipe in filename orientation first')
    if any(x.lower() in ('test','testing','03_test','test_ok','test_ng','testing_ok','testing_ng') for x in root.parts):raise ValueError('Held-out Test folder is not allowed in shadow workspace')
    if out.is_relative_to(root) or (mode!='ML Only' and out.is_relative_to(model)):raise ValueError('Output must be outside input and model folders')
    if not 0<=lower<upper<=1 or not all(0<=v<=2 for v in (top,bottom)):raise ValueError('Invalid thresholds')
    files=sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff') and p.resolve().parent==root)
    if selected_paths is not None:
        allowed={p.resolve():p for p in files};chosen=[]
        for raw in selected_paths:
            path=Path(raw).resolve(strict=True)
            if path not in allowed:raise ValueError('Selected image is not a direct input file: '+str(path))
            if allowed[path] not in chosen:chosen.append(allowed[path])
        files=chosen
    if limit:files=files[:limit]
    if not files:raise ValueError('No direct image files')
    out.mkdir(parents=True,exist_ok=False);(out/'recipe_snapshot.json').write_bytes(recipe.encode(doc));rows=[];requests=[];lo,hi=doc['settings']['low'],doc['settings']['high'];mlstart=time.monotonic()
    with (out/'ml_partial.jsonl').open('x',encoding='utf-8') as journal:
        for i,p in enumerate(files):
            if stop():break
            if psutil.virtual_memory().available<768*2**20:raise MemoryError('Available RAM below 768 MiB; partial ML journal retained')
            if i%25==0:compact.disk_check(out,0,reserve=256*2**20)
            r,g=compact.inspect_file(p,None,'filename',doc['model'],state);cat,reason,s=advanced.advanced_decision(r,lo,hi);routed=route(mode,cat,s,lower,upper) if r.get('source_sha256') else False
            rec=dict(path=str(p),filename=p.name,sha256=r.get('source_sha256',''),cell_id=r.get('cell_id',''),orientation=r.get('orientation',r.get('filename_orientation','')),ml_score=s,ml_category=cat,ml_reason=reason,routed=routed,ml_error=r.get('error') or r.get('advanced_error') or r.get('warning') or '')
            rows.append(rec);journal.write(json.dumps(rec,allow_nan=False)+'\n');journal.flush()
            if routed:requests.append(dict(path=str(p),sha256=rec['sha256']))
            progress(f'ML primary {i+1}/{len(files)}')
    ml_seconds=time.monotonic()-mlstart;dl={};worker={'status':'not_requested'}
    if requests and not stop():
        req=out/'dl_requests.json';req.write_text(json.dumps(requests),encoding='utf-8')
        try:
            job=dict(action='hybrid_shadow',model=str(model),requests=str(req),output=str(out/'dl_partial.jsonl'),opt=dict(threads=threads,batch=batch,device=device,allow_runtime_transition=allow_runtime_transition))
            if model_kind!='bg03':job.update(model_kind=model_kind,weights=weights)
            worker=dl_jobs.run(python,job,progress,stop)
        except Exception as exc:worker=dict(status='failed',error=str(exc))
        # Only trust completed worker with verified model identity; fail closed on partial.
        if worker.get('status')=='complete':
            for line in (out/'dl_partial.jsonl').read_text(encoding='utf-8').splitlines():
                r=json.loads(line);dl[(r['path'],r['sha256'])]=r
    counts=Counter();dis=[]
    for r in rows:
        d=dl.get((r['path'],r['sha256']),{});score=d.get('score');threshold=top if r['orientation']=='TOP' else bottom
        error=bool(r['routed'] and (not d or d.get('error') or d.get('orientation')!=r['orientation']));
        if model_kind!='bg03' and r['routed'] and not error:
            if not isinstance(d.get('threshold'),(float,int)) or not isinstance(score,(float,int)) or not math.isfinite(d['threshold']) or not math.isfinite(score):error=True
            else:threshold=d['threshold']
        proposal,reason=decide(mode,r['ml_category'],r['routed'],score,threshold,error)
        if (r['ml_score'] is None or not r['sha256']) and proposal==OK:proposal=REVIEW;reason='ML/ROI support unavailable'
        disagreement=bool(r['routed'] and not error and ((r['ml_category']!=OK)!=(score>=threshold)))
        r.update(dl_score=score,dl_threshold=threshold if r['routed'] and not error else None,dl_model_kind=model_kind,dl_method=d.get('method',''),dl_roi=d.get('roi',''),dl_error=d.get('error','') or ('DL result unavailable or orientation mismatch' if error else ''),dl_seconds=d.get('seconds'),shadow_candidate=proposal,reason=reason,disagreement=disagreement,operational_category=r['ml_category'],production_release=False)
        counts[proposal]+=1
        if disagreement:dis.append(r)
    fields=list(rows[0]) if rows else ['path'];
    for name,items in [('shadow_results.csv',rows),('disagreements.csv',dis)]:
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items)
    # Cell-level reporting is conservative; missing or repeated views require review.
    cellrows=advanced.cells([{**r,'category':r['shadow_candidate'],'final_score':r['ml_score']} for r in rows])
    mlcells=advanced.cells([{**r,'category':r['ml_category'],'final_score':r['ml_score']} for r in rows])
    mlby={r['cell_id']:r['category'] for r in mlcells}
    for r in cellrows:r['operational_category']=mlby[r['cell_id']];r['production_release']=False
    if cellrows:compact.write_csv(out/'shadow_cell_results.csv',cellrows,list(cellrows[0]))
    if copy_disagreements:
        dest=out/'disagreement_images';dest.mkdir()
        for r in dis:
            p=Path(r['path']);raw=p.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=r['sha256']:continue
            compact.disk_check(dest,len(raw));(dest/(r['sha256'][:16]+'_'+p.name)).write_bytes(raw)
    export_info={}
    if auto_export and not stop():
        from shadow_export import export_originals
        for cat in (REVIEW,HIGH):
            n,errors=export_originals([r for r in rows if r['shadow_candidate']==cat],out/'flagged_originals'/cat)
            export_info[cat]={'copied':n,'errors':errors}
    status='paused' if stop() else 'complete' if worker.get('status') in ('complete','not_requested') else 'partial'
    result=dict(status=status,images=len(rows),requested_images=len(files),routed=len(requests),dl_completed=len(dl),dl_errors=sum(bool(r['dl_error']) for r in rows),disagreements=len(dis),ml_counts=dict(Counter(r['ml_category'] for r in rows)),shadow_counts=dict(counts),ml_seconds=ml_seconds,elapsed_seconds=time.monotonic()-start,worker=worker,mode=mode,model_kind=model_kind,cell_counts=dict(Counter(r['category'] for r in cellrows)),thresholds=dict(top=top,bottom=bottom,lower=lower,upper=upper),recipe_sha256=recipe.digest(doc),production_ready=False,note='Unlabeled folder: no accuracy or underkill claim. Operational category is unchanged ML. No automatic release.')
    result['auto_export']=export_info;result['images_per_second']=len(rows)/max(result['elapsed_seconds'],.001);(out/'shadow_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result
