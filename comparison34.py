"""Validation-only comparison; never opens held-out Test images."""
import csv,json,time,math,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import psutil
from locate import parse_filename
import patch_dataset as ds
import comparison_checkpoint as cp
from patch_verify import records

OK='OK Candidate'
def manifest_inputs(manifest):
    root=Path(manifest).resolve(strict=True);files=('audit.json','sources.jsonl','patches.jsonl');mid={f:ds.sha(root/f) for f in files};audit=json.loads((root/'audit.json').read_text(encoding='utf-8'))
    if audit.get('status')!='complete' or audit.get('issues'):raise ValueError('Completed clean audit required')
    train=[];val=[];seen=set();split_cells={};split_hash={}
    for r in records(root/'sources.jsonl'):
        if r.get('duplicate') or r.get('exclusion'):continue
        split=r['split'];h=r['sha256'];c=r['cell_id'].upper()
        if split_cells.setdefault(c,split)!=split or split_hash.setdefault(h,split)!=split:raise ValueError('Cross-split leakage')
        if h in seen:raise ValueError('Duplicate included hash')
        seen.add(h)
        if split not in ('training','validation'):continue
        if r['label'] not in ('OK','NG') or r['orientation'] not in ('TOP','BOTTOM'):raise ValueError('Invalid source metadata')
        p=Path(r['path']).resolve(strict=True);base=Path(audit['folders'][split+'_'+r['label'].lower()]).resolve(strict=True);meta=parse_filename(p)
        if p.parent!=base or meta['cell_id'].upper()!=c or meta['filename_orientation']!=r['orientation']:raise ValueError('Source path or identity mismatch')
        (train if split=='training' else val).append(r)
    if not train or any({r['label'] for r in val if r['orientation']==o}!={'OK','NG'} for o in ('TOP','BOTTOM')):raise ValueError('Incomplete audited splits')
    return audit,mid,train,val

def validate_output(out,manifest,audit):
    out=Path(out).resolve();roots=[Path(p).resolve() for p in audit['folders'].values()]+[Path(manifest).resolve()]
    if any(out.is_relative_to(r) for r in roots):raise ValueError('Output must be outside data and manifest folders')
    return out

def run_ml(manifest,output,doc,progress,stop):
    import compact_inspection as compact,run_checkpoint,advanced,recipe
    audit,mid,train,val=manifest_inputs(manifest);out=validate_output(output,manifest,audit);out.mkdir(parents=True,exist_ok=True);state=run_checkpoint.phase_state(doc)
    if state['settings']['mode']!='advanced_only' or state['settings']['model_type']!='xgb' or doc['settings']['mode']!='filename' or not state.get('model'):raise ValueError('Select Advanced Only XGBoost in filename orientation')
    lo,hi=advanced.limits(state['settings'],'xgb',doc['settings']['low'],doc['settings']['high'])
    if abs(lo-.18)>1e-10 or abs(hi-.90)>1e-10:raise ValueError('Protected XGBoost thresholds must be .18/.90')
    cp.bind(out/'ml_identity.json',dict(manifest=mid,recipe=recipe.digest(doc),engine=cp.digest(Path(__file__)),runtime=dict(numpy=np.__version__,opencv=__import__('cv2').__version__,xgboost=__import__('xgboost').__version__)))
    journal=out/'ml_checkpoint.json';rows,peak=cp.load_rows(journal,val);peak=max(peak,psutil.Process().memory_info().rss);cp.sources_check(val[:len(rows)],stop)
    progress(f'XGBoost validation {len(rows)}/{len(val)}')
    for i in range(len(rows),len(val)):
        r=val[i]
        if stop():cp.save_rows(journal,rows,peak);raise InterruptedError('Paused')
        if psutil.virtual_memory().available<768*2**20:raise MemoryError('Low available RAM')
        t=time.monotonic();x,_=compact.inspect_file(Path(r['path']),None,'filename',doc['model'],state);cat,reason,s=advanced.advanced_decision(x,doc['settings']['low'],doc['settings']['high'])
        if x.get('source_sha256')!=r['sha256'] or x.get('orientation',x.get('filename_orientation'))!=r['orientation'] or str(x.get('cell_id','')).upper()!=r['cell_id'].upper():raise ValueError('ML source identity mismatch')
        rows.append(dict(sha256=r['sha256'],cell_id=r['cell_id'],orientation=r['orientation'],actual=r['label'],score=s,flagged=cat!=OK,error=reason if s is None else '',seconds=time.monotonic()-t,category=cat));peak=max(peak,psutil.Process().memory_info().rss);progress(f'XGBoost validation {i+1}/{len(val)}')
        if (i+1)%10==0 or i+1==len(val) or stop():cp.save_rows(journal,rows,peak)
    write(out/'xgboost_scores.csv',rows);ds.atomic(out/'xgboost_meta.json',dict(manifest=mid,recipe_sha256=recipe.digest(doc),score_sha256=ds.sha(out/'xgboost_scores.csv'),elapsed_seconds=sum(r['seconds'] for r in rows),peak_sampled_rss_mib=peak/2**20,thresholds=[lo,hi],images=len(rows)))
    return out

def write(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def identity(r):return (r['sha256'],r['cell_id'].upper(),r['orientation'],r.get('actual',r.get('label')))
def metrics(rows):
    from bg_benchmark import auc as rank_auc
    out={}
    for o in ('ALL','TOP','BOTTOM'):
        rs=[r for r in rows if o=='ALL' or r['orientation']==o];ok=[r for r in rs if r['actual']=='OK'];ng=[r for r in rs if r['actual']=='NG'];valid=[r for r in rs if not r['error'] and r['score'] is not None];accepted=sum(not r['flagged'] for r in ok);miss=sum(not r['flagged'] for r in ng)
        # Scores from different direction-specific methods are not comparable across orientations.
        auc=rank_auc(valid,'score') if o!='ALL' and len({r['actual'] for r in valid})==2 else None
        out[o]=dict(images=len(rs),ok=len(ok),ng=len(ng),ok_accepted=accepted,ok_acceptance=accepted/len(ok),underkill=miss,flagged=sum(r['flagged'] for r in rs),errors=sum(bool(r['error']) for r in rs),auc=auc,seconds=sum(r['seconds'] for r in rs))
    return out

def score_rows(val,fn,progress,stop,label,journal):
    rows,peak=cp.load_rows(journal,val);peak=max(peak,psutil.Process().memory_info().rss)
    cp.sources_check(val[:len(rows)],stop)
    progress(f'{label} validation {len(rows)}/{len(val)}')
    for i in range(len(rows),len(val)):
        r=val[i]
        if stop():cp.save_rows(journal,rows,peak);raise InterruptedError('Paused')
        t=time.monotonic()
        try:z=fn(r)
        except InterruptedError:cp.save_rows(journal,rows,peak);raise
        rows.append(dict(sha256=r['sha256'],cell_id=r['cell_id'],orientation=r['orientation'],actual=r['label'],**z,seconds=time.monotonic()-t));peak=max(peak,psutil.Process().memory_info().rss)
        if (i+1)%10==0 or i+1==len(val) or stop():cp.save_rows(journal,rows,peak)
        progress(f'{label} validation {i+1}/{len(val)}')
    return rows,dict(elapsed_seconds=sum(r['seconds'] for r in rows),peak_sampled_rss_mib=peak/2**20)

def calibrate(rows,methods):
    from bg_benchmark import auc
    chosen={}
    for o in ('TOP','BOTTOM'):
        rs=[r for r in rows if r['orientation']==o];valid=[r for r in rs if not r['error']];ng=[r for r in valid if r['actual']=='NG']
        if not ng:raise ValueError('No valid NG to calibrate '+o)
        options=[]
        for method in methods:
            t=min(float(r[method]) for r in ng);accepted=sum(r['actual']=='OK' and r[method]<t for r in valid);a=auc(valid,method);options.append((accepted,a if a is not None else -1,method,t))
        _,_,method,t=max(options);chosen[o]=dict(method=method,threshold=t)
    return chosen

def run(manifest,queue,weights,teachers,output,opt,presets,steps,penalty_dir,progress,stop,eval_device="cpu"):
    with cp.lock(Path(output)/'worker.lock'):
        return _run(manifest,queue,weights,teachers,output,opt,presets,steps,penalty_dir,progress,stop,eval_device)

def _run(manifest,queue,weights,teachers,output,opt,presets,steps,penalty_dir,progress,stop,eval_device="cpu"):
    import bg_engine as e
    import efficient_ad as ea
    from orientation_pc import OrientationModel
    from bg_benchmark import write_csv
    from bg_engine import torch
    import gc
    opt=e.checked_settings(opt);audit,mid,train,val=manifest_inputs(manifest);out=validate_output(output,manifest,audit)
    if not out.is_dir():raise ValueError('Run ML stage first')
    if not presets or any(p not in ea.PRESETS for p in presets) or not 1<=steps<=100000:raise ValueError('Invalid EA settings')
    train_ok=[r for r in train if r['label']=='OK'];eval_device,_=e.hp.resolve_device(eval_device,torch);evalopt={**opt,'device':eval_device};m=json.loads((out/'xgboost_meta.json').read_text(encoding='utf-8'))
    if m['manifest']!=mid or m['score_sha256']!=ds.sha(out/'xgboost_scores.csv'):raise ValueError('ML result identity mismatch')
    with (out/'xgboost_scores.csv').open(encoding='utf-8-sig') as f:ml=list(csv.DictReader(f))
    if [identity(r) for r in ml]!=[identity(r) for r in val]:raise ValueError('ML/validation identities differ')
    for r in ml:r.update(score=float(r['score']) if r['score'] else None,flagged=r['flagged']=='True',seconds=float(r['seconds']))
    if penalty_dir:
        pr=Path(penalty_dir).resolve(strict=True)
        for base in audit['folders'].values():
            base=Path(base).resolve()
            if pr.is_relative_to(base) or base.is_relative_to(pr):raise ValueError('Penalty folder overlaps audited data')
        forbidden={r['sha256'] for r in records(Path(manifest)/'sources.jsonl')}
        for p in pr.rglob('*'):
            if stop():raise InterruptedError('Paused')
            if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png') and ds.sha(p) in forbidden:raise ValueError('Penalty image duplicates audited cell')
    # Reject missing/incompatible teacher state dictionaries before expensive DL work.
    for size in {ea.PRESETS[p][0] for p in presets}:
        if not teachers.get(size):raise ValueError('Select pretrained '+size+' teacher')
        teacher=ea.load_teacher(size,teachers[size],'cpu');del teacher
    config=dict(manifest=mid,queue=str(Path(queue).resolve()),weights_sha256=ds.sha(Path(weights)),teachers={k:ds.sha(Path(v)) for k,v in teachers.items() if v},options=opt,presets=presets,steps=steps,penalty_dir=penalty_dir,device=opt['device'],evaluation_device=eval_device,runtime=e.runtime_id(),ml_sha256=m['score_sha256'],engine={p:ds.sha(Path(__file__).with_name(p)) for p in ('comparison34.py','orientation_pc.py','efficient_ad.py')},production_ready=False)
    config['queue_hashes']=cp.queue_hashes(queue);config['checkpoint_schema']=1;config['engine']['comparison_checkpoint.py']=cp.digest(Path(__file__).with_name('comparison_checkpoint.py'));config['penalty_hashes']={str(p):cp.digest(p) for p in sorted(Path(penalty_dir).rglob('*')) if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')} if penalty_dir else {};cp.bind(out/'comparison_config.json',config)
    cp.sources_check(train_ok,stop);cp.sources_check(val,stop)
    probe_val=[next(r for r in val if r['orientation']==o and r['label']==l) for o in ('TOP','BOTTOM') for l in ('OK','NG')];probe_rows=cp.read(out/'probe_checkpoint.json') if (out/'probe_checkpoint.json').exists() else []
    def probe(label,full,score_fn=None):
        ref={r['sha256']:r for r in full}
        for r in probe_val:
            if stop():raise InterruptedError('Paused')
            if any(x['model']==label and x['sha256']==r['sha256'] for x in probe_rows):continue
            a=ref[r['sha256']];before=time.monotonic();b=score_fn(r) if score_fn is not None else a;seconds=time.monotonic()-before if score_fn is not None else a['seconds'];probe_rows.append(dict(model=label,sha256=r['sha256'],cell_id=r['cell_id'],orientation=r['orientation'],actual=r['label'],cpu_seconds=seconds,validation_score=a['score'],cpu_score=b['score'],decision_changed=a['flagged']!=b['flagged'],error=b.get('error','')))
            cp.atomic(out/'probe_checkpoint.json',probe_rows)
            progress(f'{label} CPU speed probe {len([x for x in probe_rows if x["model"]==label])}/4')
        progress(f'{label} CPU speed probe 4/4');write(out/'cpu_speed_probe.csv',probe_rows)
    reports=[];allrows={'XGBoost':ml};probe('XGBoost',ml);reports.append(dict(model='XGBoost',calibration='frozen .18/.90',metrics=metrics(ml),timing={k:m[k] for k in ('elapsed_seconds','peak_sampled_rss_mib')}))
    def save():
        flat=[]
        for rep in reports:
            for scope,m in rep['metrics'].items():flat.append(dict(model=rep['model'],scope=scope,calibration=rep['calibration'],**m))
        write(out/'comparison_metrics.csv',flat)
        ds.atomic(out/'comparison_summary.json',dict(status='partial',reports=reports,production_ready=False,note='Validation selection only; Test untouched. No automatic release. Per-model sampled worker RSS, not isolated process peak.'))
    save();pc=OrientationModel(queue,weights,evalopt,mid)
    def pc_score(r):
        e.guard();z=pc.score(r,stop);return {**z,'error':''}
    rows,timing=score_rows(val,pc_score,progress,stop,'Orientation PatchCore',out/'pc_checkpoint.json');pc.verify();write(out/'orientation_patchcore_scores.csv',rows);allrows['Orientation PatchCore']=rows
    # Compare re-run scores with exact original Validation score identity and float32 boundary.
    from orientation_pc import SELECT
    old={}
    for o,(preset,bank,method,t) in SELECT.items():
        with (Path(queue)/preset/(bank+'_scores.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['orientation']==o:old[identity(r)]=(float(r[method]),bool(np.float32(float(r[method]))>=np.float32(t)))
    if set(old)!={identity(r) for r in rows}:raise ValueError('Original PatchCore score identity mismatch')
    drift=[dict(sha256=r['sha256'],cell_id=r['cell_id'],orientation=r['orientation'],actual=r['actual'],original=old[identity(r)][0],current=r['score'],delta=r['score']-old[identity(r)][0],decision_changed=r['flagged']!=old[identity(r)][1]) for r in rows];write(out/'patchcore_reproducibility.csv',drift)
    reports.append(dict(model='Orientation PatchCore',calibration='frozen MS-01/MB-01 TOP, MS-03/MB-01 BOTTOM',metrics=metrics(rows),timing=timing,max_abs_delta=max(abs(r['delta']) for r in drift),decision_changes=sum(r['decision_changed'] for r in drift)));save();del pc;gc.collect()
    if eval_device=='cuda':
        cpu_pc=OrientationModel(queue,weights,{**opt,'device':'cpu'},mid);probe('Orientation PatchCore',rows,lambda r:{**cpu_pc.score(r,stop),'error':''});cpu_pc.verify();del cpu_pc;gc.collect()
    else:probe('Orientation PatchCore',rows)
    if torch.cuda.is_available():torch.cuda.empty_cache()
    for preset in presets:
        size,tile=ea.PRESETS[preset];teacher=teachers.get(size)
        if not teacher:raise ValueError('Select pretrained '+size+' teacher')
        model=ea.train(train_ok,audit,preset,teacher,out/preset,opt,steps,penalty_dir,progress,stop)
        model.to(eval_device)
        if torch.cuda.is_available():torch.cuda.empty_cache()
        def infer(r):
            e.guard();return {**model.score(r,audit,min(opt['batch'],4 if size=='small' else 2),stop),'error':''}
        raw,timing=score_rows(val,infer,progress,stop,preset,out/preset/'validation_checkpoint.json');write(out/preset/'raw_scores.csv',raw);cal=calibrate(raw,ea.METHODS);rows=[]
        for r in raw:
            method=cal[r['orientation']]['method'];threshold=cal[r['orientation']]['threshold'];s=float(r[method]);rows.append(dict(sha256=r['sha256'],cell_id=r['cell_id'],orientation=r['orientation'],actual=r['actual'],score=s,method=method,threshold=threshold,flagged=s>=threshold,error=r['error'],seconds=r['seconds']))
        write(out/preset/'scores.csv',rows);ds.atomic(out/preset/'validation_calibration.json',dict(orientation=cal,manifest=mid,score_sha256=ds.sha(out/preset/'scores.csv'),model_sha256=ds.sha(out/preset/'model.json'),production_ready=False));allrows[preset]=rows;reports.append(dict(model=preset,calibration='selected on Validation',metrics=metrics(rows),timing=timing,orientation=cal,model_metadata=json.loads((out/preset/'model.json').read_text(encoding='utf-8'))));save()
        if eval_device=='cuda':
            model.to('cpu')
            def cpu_ea(r):
                method=cal[r['orientation']]['method'];t=cal[r['orientation']]['threshold'];s=model.score(r,audit,min(opt['batch'],4 if size=='small' else 2),stop)[method];return dict(score=s,flagged=s>=t,error='')
            probe(preset,rows,cpu_ea)
        else:probe(preset,rows)
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    progress('Final comparison 0/1');comparisons=[];dis=[]
    for label,rs in allrows.items():
        if label=='XGBoost':continue
        if [identity(r) for r in rs]!=[identity(r) for r in ml]:raise ValueError('Comparison identity mismatch')
        for a,b in zip(ml,rs):
            if a['flagged']!=b['flagged']:dis.append(dict(model=label,sha256=a['sha256'],cell_id=a['cell_id'],orientation=a['orientation'],actual=a['actual'],ml_flagged=a['flagged'],dl_flagged=b['flagged'],ml_score=a['score'],dl_score=b['score']))
        comparisons.append(dict(model=label,ml_only_flagged=sum(a['flagged'] and not b['flagged'] for a,b in zip(ml,rs)),dl_only_flagged=sum(not a['flagged'] and b['flagged'] for a,b in zip(ml,rs)),conservative_union_flagged=sum(a['flagged'] or b['flagged'] for a,b in zip(ml,rs)),conservative_union_underkill=sum(a['actual']=='NG' and not(a['flagged'] or b['flagged']) for a,b in zip(ml,rs))))
    if dis:write(out/'disagreements.csv',dis)
    write(out/'hybrid_comparison.csv',comparisons)
    if e.manifest_id(Path(manifest))!=mid:raise ValueError('Manifest changed')
    summary=dict(status='complete',reports=reports,hybrid=comparisons,production_ready=False,evaluation_device=eval_device,cpu_speed_probe='Four fixed views (TOP/BOTTOM × OK/NG), no threshold retuning; timing is exploratory and not company throughput.',note='Validation-selected results are optimistic. Test images not opened. EfficientAD ROI adaptation; compare speeds only on same device and settings. No automatic release.')
    save();ds.atomic(out/'comparison_summary.json',summary);progress('Final comparison 1/1');return summary
