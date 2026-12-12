"""Resumable shadow inspection. Each ML row and verified DL chunk is committed locally."""
import json,time,math,hashlib,csv,sys,uuid
from collections import Counter
from pathlib import Path
import psutil,compact_inspection as compact,run_checkpoint,advanced,recipe,dl_jobs
from locate import parse_filename
from hybrid_policy import *
from comparison_checkpoint import atomic,bind,read,digest,lock
from model_registry36 import model_record,verify,local_root
from inspection_store36 import Store,HistoryIndex
from shadow_export import export_originals,export_categories
from safety363 import effective_threshold,validate_margin

CHUNK=64
SUFFIXES=('.jpg','.jpeg','.png','.bmp','.tif','.tiff')

def resolve_inputs(folder, output, selected_paths=None):
    """Resolve the exact queue snapshot, not a directory rescan, when supplied."""
    protected={'test','testing','03_test','test_ok','test_ng','testing_ok','testing_ng'}
    def check(p):
        if any(x.lower() in protected for x in p.parts):
            raise ValueError('Held-out Test folder is not allowed in shadow workspace: '+str(p))
    out=Path(output).resolve()
    if selected_paths is None:
        root=Path(folder).resolve(strict=True)
        if not root.is_dir():raise ValueError('Select a valid image folder')
        check(Path(folder).absolute());check(root)
        if out.is_relative_to(root):raise ValueError('Output must be outside input folder')
        files=sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES and p.resolve().parent==root)
    else:
        files=[];seen=set()
        for raw in selected_paths:
            raw=Path(raw);p=raw.resolve(strict=True)
            check(raw.absolute());check(p)
            if not p.is_file() or p.suffix.lower() not in SUFFIXES:raise ValueError('Invalid queued image: '+str(raw))
            if out.is_relative_to(p.parent):raise ValueError('Output must be outside every input folder: '+str(p.parent))
            if p not in seen:files.append(p);seen.add(p)
        if not files:raise ValueError('No queued images')
        # Legacy folder field is informational for queue mode; never enumerate it.
        root=Path(folder).resolve() if folder else files[0].parent
    if not files:raise ValueError('No image files')
    return root,files

def run(folder,output,doc,python,model,mode,lower,upper,top,bottom,threads,batch,limit,progress,stop,copy_disagreements=False,device='cpu',allow_runtime_transition=False,selected_paths=None,auto_export=False,model_kind='bg03',weights='',mixed=None,resume=False,safety_margin=.0001,merge_export=False,split_export=True):
    safety_margin=validate_margin(safety_margin)
    start=time.monotonic();out=Path(output).resolve();root,files=resolve_inputs(folder,out,selected_paths);state=run_checkpoint.phase_state(doc)
    if state['settings']['mode']!='advanced_only' or state['settings']['model_type']!='xgb' or not state.get('model') or doc['settings']['mode']!='filename':raise ValueError('Load compatible Advanced Only / XGBoost recipe in filename orientation first')
    if str(out).startswith('\\\\'):raise ValueError('SQLite checkpoint output must use an approved local disk, not a UNC network share')
    if mode not in MODES or not 0<=lower<upper<=1 or not all(0<=v<=2 for v in (top,bottom)):raise ValueError('Invalid thresholds or mode')
    records={}
    if mode!='ML Only':
        if model_kind=='mixed':records={o:verify(mixed[o]) for o in ('TOP','BOTTOM')}
        else:
            r=model_record(model,model_kind,weights);records={o:r for o in ('TOP','BOTTOM')}
        if any(out.is_relative_to(Path(r['folder'])) for r in records.values()):raise ValueError('Output must be outside model folders')
        python=str(Path(python).resolve(strict=True))
    if limit:files=files[:limit]
    if not files:raise ValueError('No direct image files')
    if not resume:out.mkdir(parents=True,exist_ok=False)
    elif not (out/'hybrid_resume_config.json').is_file():raise ValueError('Not a resumable 3.6 inspection')
    with lock(out/'run.lock'):
        source=Path(__file__).resolve().parent
        engine={n:digest(source/n) for n in ('hybrid_resume36.py','safety363.py','inspection_store36.py','model_registry36.py','hybrid_policy.py','hybrid_dl.py','experimental_shadow.py','orientation_pc.py','efficient_ad.py','patchcore_worker.py','bg_engine.py','bg_preprocess.py','experiment_engine.py','spatial_benchmark.py','compact_inspection.py','advanced.py','locate.py','roi_patches.py','roi_config.py','patch_settings.py','learning.py','classification.py','score_details.py','hardware_policy.py','run_checkpoint.py')}
        cfg=dict(schema=1,folder=str(root),output=str(out),recipe_sha256=recipe.digest(doc),python=python,python_sha256=digest(python) if records else '',model=str(model),mode=mode,lower=lower,upper=upper,top=top,bottom=bottom,threads=threads,batch=batch,limit=limit,device=device,allow_runtime_transition=allow_runtime_transition,selected_paths=[str(p) for p in files],copy_disagreements=copy_disagreements,auto_export=auto_export,merge_export=bool(merge_export),split_export=bool(split_export),safety_margin=safety_margin,model_kind=model_kind,weights=weights,mixed=records,engine=engine,runtime={'python':sys.version,'opencv':compact.cv2.__version__ if hasattr(compact,'cv2') else '', 'recipe_engine':recipe.engine(),'xgboost':__import__('xgboost').__version__,'scikit_learn':__import__('sklearn').__version__})
        bind(out/'hybrid_resume_config.json',cfg)
        policy_id=recipe.digest({k:v for k,v in cfg.items() if k not in ('folder','output','selected_paths','limit','copy_disagreements','auto_export','merge_export','split_export')})
        if not (out/'recipe_snapshot.json').exists():atomic(out/'recipe_snapshot.json',doc)
        if recipe.digest(read(out/'recipe_snapshot.json'))!=cfg['recipe_sha256']:raise ValueError('Recipe snapshot changed')
        with Store(out) as db:
            db.put('status','running');elapsed=db.get('elapsed_seconds',0);mlseconds=db.get('ml_seconds',0);phase_start=time.monotonic()
            try:
                db.initialize(files,parse_filename,stop);rows=db.all()
                if db.get('prior_matches') is None:
                    try:
                        with HistoryIndex(local_root()/'inspection_history36.sqlite3') as idx:db.put('prior_matches',idx.matches(rows,out,policy_id))
                    except Exception as exc:db.put('prior_matches',[]);db.put('prior_index_error',str(exc))
                unique=[r for r in rows if r['alias_of'] is None];lo,hi=doc['settings']['low'],doc['settings']['high'];n=sum(r['ml'] is not None for r in unique);progress(f'ML primary {n}/{len(unique)}')
                for row in unique:
                    if stop():raise InterruptedError('Paused')
                    if row['ml'] is not None:continue
                    if psutil.virtual_memory().available<768*2**20:raise MemoryError('Available RAM below 768 MiB')
                    if n%25==0:compact.disk_check(out,0,reserve=256*2**20)
                    t=time.monotonic();p=Path(row['path']);r,g=compact.inspect_file(p,None,'filename',doc['model'],state);cat,reason,s=advanced.advanced_decision(r,lo,hi);h=r.get('source_sha256','')
                    if digest(p)!=row['sha'] or (h and h!=row['sha']):raise ValueError('Source changed: '+str(p))
                    o=r.get('orientation',r.get('filename_orientation',''));cell=r.get('cell_id','');routed=route(mode,cat,s,lower,upper) if h else False
                    if o!=row['orientation'] or cell!=row['cell'] or o not in ('TOP','BOTTOM'):
                        if cat==OK:cat=REVIEW
                        routed=False;reason='Filename identity unavailable or mismatch'
                    rec=dict(path=str(p),filename=p.name,sha256=h,cell_id=cell,orientation=o,ml_score=s,ml_category=cat,ml_reason=reason,routed=routed,ml_error=r.get('error') or r.get('advanced_error') or r.get('warning') or '',ml_seconds=time.monotonic()-t)
                    db.ml(row['idx'],rec);mlseconds+=rec['ml_seconds'];n+=1;progress(f'ML primary {n}/{len(unique)}')
                db.put('ml_seconds',mlseconds);rows=db.all();routed=[r for r in rows if r['alias_of'] is None and r['ml'] and json.loads(r['ml'])['routed']];done=sum(r['dl'] is not None for r in routed);progress(f'DL secondary {done}/{len(routed)}')
                # Different directions may use different models. Each worker verifies the complete chunk before DB commit.
                for o in ('TOP','BOTTOM'):
                    pending=[r for r in routed if r['orientation']==o and r['dl'] is None]
                    if not pending:continue
                    m=verify(records[o]);kind=m['kind']
                    for offset in range(0,len(pending),CHUNK):
                        if stop():raise InterruptedError('Paused')
                        group=pending[offset:offset+CHUNK];scratch=out/'dl_work';scratch.mkdir(exist_ok=True);tag=uuid.uuid4().hex;req=scratch/(tag+'.json');res=scratch/(tag+'.jsonl');atomic(req,[dict(path=r['path'],sha256=r['sha']) for r in group])
                        job=dict(action='hybrid_shadow',model=m['folder'],requests=str(req),output=str(res),opt=dict(threads=threads,batch=batch,device=device,allow_runtime_transition=allow_runtime_transition))
                        if kind!='bg03':job.update(model_kind=kind,weights=m['weights'])
                        try:
                            def tick(s):
                                import re
                                match=re.search(r'DL secondary (\d+)/(\d+)',s)
                                if match:progress(f'DL secondary {done}/{len(routed)} · verifying chunk {match[1]}/{match[2]}')
                                else:progress(s)
                            worker=dl_jobs.run(python,job,tick,stop)
                            if stop() or worker.get('status')=='paused':raise InterruptedError('Paused; unverified DL chunk will be retried')
                            if worker.get('status')!='complete':raise RuntimeError('DL worker failed: '+str(worker))
                            verify(m)
                            expected=m['files']['queue_summary.json' if kind=='orientation' else 'model.json']
                            if worker.get('model_sha256')!=expected:raise ValueError('DL worker model identity mismatch')
                            runtime={k:worker.get(k) for k in ('worker_runtime','resolved_device','cuda_gpu')};runtime['cuda_gpu']=(runtime['cuda_gpu'] or {}).get('name');previous=db.get('worker_runtime')
                            if previous is not None and runtime!=previous:raise ValueError('DL runtime changed; start a new run')
                            db.put('worker_runtime',runtime)
                            result=[json.loads(line) for line in res.read_text(encoding='utf-8').splitlines()]
                            if [(r['path'],r['sha256']) for r in result]!=[(r['path'],r['sha']) for r in group]:raise ValueError('DL output identity mismatch')
                            for r,dr in zip(group,result):
                                if digest(r['path'])!=r['sha']:raise ValueError('Source changed: '+r['path'])
                                dr.update(model_id=m['id'],model_kind=kind)
                            db.dl([(r['idx'],dr) for r,dr in zip(group,result)]);done+=len(group);progress(f'DL secondary {done}/{len(routed)}')
                        finally:req.unlink(missing_ok=True);res.unlink(missing_ok=True)
                if stop():raise InterruptedError('Paused')
                for row in db.all():
                    if stop():raise InterruptedError('Paused')
                    if digest(row['path'])!=row['sha']:raise ValueError('Source changed: '+row['path'])
                for m in records.values():verify(m)
                db.put('status','complete')
            except InterruptedError:db.put('status','paused')
            except Exception:db.put('status','failed');raise
            finally:
                db.put('elapsed_seconds',elapsed+time.monotonic()-start);db.put('ml_seconds',sum(json.loads(r['ml']).get('ml_seconds',0) for r in db.all() if r['ml']))
            status=db.get('status');rows=db.all();outputrows=[];dis=[];aliases=[];identities={}
            for row in rows:
                identities.setdefault(row['sha'],set()).add((row['cell'].upper(),row['orientation']))
            conflicting={h for h,ident in identities.items() if len(ident)>1}
            for row in rows:
                if row['alias_of'] is not None:aliases.append(dict(path=row['path'],sha256=row['sha'],cell_id=row['cell'],orientation=row['orientation'],original_path=rows[row['alias_of']]['path']));continue
                if not row['ml']:continue
                r=json.loads(row['ml']);d=json.loads(row['dl']) if row['dl'] else {};score=d.get('score');kind=d.get('model_kind',records.get(r['orientation'],{}).get('kind',model_kind));threshold=top if r['orientation']=='TOP' else bottom
                if model_kind=='mixed' and kind=='bg03':threshold=records[r['orientation']]['orientation'][r['orientation']]['threshold']
                error=bool(r['routed'] and (not d or d.get('error') or d.get('orientation')!=r['orientation'] or not isinstance(score,(int,float)) or not math.isfinite(score)))
                if kind!='bg03' and r['routed'] and not error:
                    threshold=d.get('threshold');error=not isinstance(threshold,(int,float)) or not math.isfinite(threshold)
                nominal=threshold
                if r['routed'] and not error:threshold=effective_threshold(kind,threshold,safety_margin)
                proposal,reason=decide(mode,r['ml_category'],r['routed'],score,threshold,error)
                if (r['ml_score'] is None or not r['sha256']) and proposal==OK:proposal=REVIEW;reason='ML/ROI support unavailable'
                if row['sha'] in conflicting and proposal==OK:proposal=REVIEW;reason='Same bytes with conflicting cell/view identity'
                disagreement=bool(r['routed'] and not error and ((r['ml_category']!=OK)!=(score>=threshold)))
                r.update(db_index=row['idx'],identity_conflict=row['sha'] in conflicting,dl_score=score,dl_nominal_threshold=nominal if r['routed'] and not error else None,dl_safety_margin=safety_margin if kind=='orientation' else 0.,dl_threshold=threshold if r['routed'] and not error else None,dl_model_kind=kind,dl_model_id=d.get('model_id',''),dl_method=d.get('method',''),dl_roi=d.get('roi',''),dl_error=d.get('error','') or ('DL result unavailable or orientation mismatch' if error else ''),dl_seconds=d.get('seconds'),shadow_candidate=proposal,reason=reason,disagreement=disagreement,operational_category=r['ml_category'],production_release=False);outputrows.append(r)
                if disagreement:dis.append(r)
            def write(name,items,fields):
                tmp=out/(name+'.tmp')
                with tmp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items);f.flush()
                tmp.replace(out/name)
            fields=list(outputrows[0]) if outputrows else ['path'];write('shadow_results.csv',outputrows,fields);write('disagreements.csv',dis,fields);write('duplicate_aliases.csv',aliases,['path','sha256','cell_id','orientation','original_path'])
            prior=db.get('prior_matches',[]);write('prior_matches.csv',prior,['path','sha256','cell_id','orientation','prior_run','prior_path','same_configuration'])
            cellrows=advanced.cells([{**r,'category':r['shadow_candidate'],'final_score':r['ml_score']} for r in outputrows]);mlcells=advanced.cells([{**r,'category':r['ml_category'],'final_score':r['ml_score']} for r in outputrows]);mlby={r['cell_id']:r['category'] for r in mlcells}
            for r in cellrows:r['operational_category']=mlby[r['cell_id']];r['production_release']=False
            if cellrows:write('shadow_cell_results.csv',cellrows,list(cellrows[0]))
            export_info={}
            if status=='complete':
                if copy_disagreements:
                    n,errors=export_originals(dis,out/'disagreement_images');export_info['disagreements']={'copied':n,'errors':errors}
                if auto_export:
                    export_info.update(export_categories([r for r in outputrows if r['shadow_candidate'] in (REVIEW,HIGH)],out/'flagged_originals',merge_export,split_export))
            summary=dict(status=status,images=len(outputrows),requested_images=sum(r['alias_of'] is None for r in rows) if rows else len(files),input_files=len(files),duplicate_aliases=len(aliases),prior_matches=len(prior),identity_conflicts=sum(r['identity_conflict'] for r in outputrows),prior_index_error=db.get('prior_index_error',''),routed=sum(r['routed'] for r in outputrows),dl_completed=sum(r['dl'] is not None for r in rows),dl_errors=sum(bool(r['dl_error']) for r in outputrows),disagreements=len(dis),ml_counts=dict(Counter(r['ml_category'] for r in outputrows)),shadow_counts=dict(Counter(r['shadow_candidate'] for r in outputrows)),ml_seconds=db.get('ml_seconds',0),elapsed_seconds=db.get('elapsed_seconds',0),worker={'status':status,'runtime':db.get('worker_runtime')},mode=mode,model_kind=model_kind,models={o:r['id'] for o,r in records.items()},cell_counts=dict(Counter(r['category'] for r in cellrows)),thresholds=dict(top=top,bottom=bottom,lower=lower,upper=upper,safety_margin=safety_margin),export_layout=dict(merge=merge_export,split=split_export),recipe_sha256=cfg['recipe_sha256'],production_ready=False,note='Shadow only; no automatic release. Exact same SHA + cell + view aliases are audited separately. No cross-run score reuse.',auto_export=export_info)
            summary['images_per_second']=len(outputrows)/max(summary['elapsed_seconds'],.001);atomic(out/'shadow_summary.json',summary)
            if status=='complete':
                try:
                    with HistoryIndex(local_root()/'inspection_history36.sqlite3') as idx:idx.index(rows,out,policy_id)
                except Exception as exc:summary['prior_index_error']=str(exc);atomic(out/'shadow_summary.json',summary)
            return summary
