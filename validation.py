"""Read-only holdout evaluation using the exact existing inspection/classification path."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from path_settings import report_folder
from datetime import datetime, timezone
from locate import image_files, parse_filename
from compact_inspection import inspect_file, classify, STORAGE_VERSION
from classification import CATEGORIES
import recipe
import run_checkpoint
import advanced
import validation_recovery as recovery
from scipy.stats import beta


def cell_id(f):
    try: return parse_filename(f)['cell_id'].upper()
    except ValueError: return ''


def metrics(rows):
    matrix={a:{c:0 for c in CATEGORIES} for a in ('OK','NG')}
    for r in rows:
        if r['included']: matrix[r['actual']][r['category']]+=1
    ok,ng=matrix['OK'],matrix['NG']; a,b,c=[ok[k] for k in CATEGORIES]; d,e,f=[ng[k] for k in CATEGORIES]
    n_ok=a+b+c; n_ng=d+e+f; total=n_ok+n_ng
    def rate(x,y):return x/y if y else None
    return dict(matrix=matrix,evaluated=total,actual_ok=n_ok,actual_ng=n_ng,
                underkill=rate(d,n_ng),underkill_upper95=(1.0 if d==n_ng else float(beta.ppf(.95,d+1,n_ng-d))) if n_ng else None,overkill=rate(c,n_ok),high_ng_recall=rate(f,n_ng),
                ng_capture=rate(e+f,n_ng),high_ng_precision=rate(f,c+f),
                review_rate=rate(b+e,total),manual_review_count=b+c+e+f,manual_review_rate=rate(b+c+e+f,total),ok_acceptance=rate(a,n_ok),
                roi_or_inspection_issue_rate=rate(sum(bool(r.get('inspection_issue')) for r in rows if r['included']),total))


def run(ok_folder,ng_folder,output,snapshot,progress=None,checkpoint=None,resume=False,cancel=None):
    model=snapshot['model']; recipe.check_model(model)
    if not model:raise ValueError('A trained model is required.')
    low,high,mode=(snapshot['settings'][k] for k in ('low','high','mode'))
    ok_folder,ng_folder=Path(ok_folder).resolve(),Path(ng_folder).resolve()
    if ok_folder==ng_folder:raise ValueError('Choose separate OK and NG validation folders.')
    checkpoint=Path(checkpoint) if checkpoint else recovery.new_path()
    fingerprint=recovery.signature(snapshot)
    saved=recovery.load(checkpoint) if resume else None
    if checkpoint.exists() and not resume:raise ValueError('Checkpoint already exists; use Resume.')
    if saved and saved['fingerprint']!=fingerprint:raise ValueError('Recipe or inspection engine changed; start a new validation.')
    # Save-only recovery can finish reports even when the source is offline.
    save_only=bool(saved and saved.get('inspection_complete'))
    if save_only:
        manifest=saved['manifest']
    else:
        if progress:progress(0,0,'Verifying validation file hashes…')
        manifest=recovery.scan(ok_folder,ng_folder)
        if saved and recovery.identity(manifest)!=recovery.identity(saved['manifest']):raise ValueError('Folder contents, labels, names or SHA256 differ from original validation.')
    files=[(Path(r['source']),r['actual']) for r in manifest]
    hashes={(r['actual'],r['filename']):r['sha256'] for r in manifest}
    if {label for _,label in files}!={'OK','NG'}:raise ValueError('Both folders must contain supported images.')
    state=run_checkpoint.phase_state(snapshot); am=state.get('model') or {}; retained=(snapshot.get('phase2') or {}).get('model') or {}; training={**model['samples'],**retained.get('samples',{}),**retained.get('calibration',{}).get('samples',{}),**am.get('samples',{}),**am.get('calibration',{}).get('samples',{})}; 
    for retained_model in advanced.model_bank(snapshot.get('phase2')).values():training.update(retained_model['samples']);training.update(retained_model.get('calibration',{}).get('samples',{}))
    train_cells={cell_id(s['filename']) for s in training.values()}-{''}
    rows=[]; groups={}; total=len(files)
    for i,(f,label) in enumerate(files,1):
        if progress:progress(i,total,'Checking holdout overlap · '+f.name)
        r=dict(source=str(f),filename=f.name,cell_id=cell_id(f),actual=label,sha256='',included=False,exclusion='',category='',model_score='',orientation='',status='',inspection_issue=False,reason='',roi_method='',legacy_category='',hybrid_category='',hybrid_score='',advanced_error='',ml_score='',lr_score='',rf_score='',xgb_score='',lr_category='',rf_category='',xgb_category='',advanced_category='',ensemble_category='',final_score='',edge_score='',blob_score='',curvature_score='',roi_support='',edge_ratio='',blob_ratio='',curvature_ratio='',legacy_quality_ok=False,advanced_quality_ok=False,retry_required=False)
        rows.append(r)
        r['sha256']=hashes[(label,f.name)]
        groups.setdefault(r['sha256'],[]).append(r)
    # Any exact training overlap also excludes every known validation view of that cell.
    train_cells.update(r['cell_id'] for r in rows if r['sha256'] in training and r['cell_id'])
    for key,group in groups.items():
        conflict=len({r['actual'] for r in group})>1
        for j,r in enumerate(group):
            if conflict:r['exclusion']='Conflicting OK/NG labels for identical file'
            elif key in training:r['exclusion']='Exact training image overlap'
            elif r['cell_id'] in train_cells:r['exclusion']='Training Cell ID overlap'
            elif j:r['exclusion']='Duplicate validation image'
            else:r['included']=True
    if saved:
        old={(r['actual'],r['filename'],r['sha256']):r for r in saved['rows']}
        for r in rows:
            previous=old[(r['actual'],r['filename'],r['sha256'])]
            if previous['included'] and previous.get('category') and not previous.get('retry_required'):
                source=r['source'];r.update(previous);r['source']=source
    def persist(complete=False):
        recovery.save(checkpoint,dict(schema=1,fingerprint=fingerprint,manifest=manifest,rows=rows,inspection_complete=complete,comparison_error=comparison_error,provenance=provenance))
    eligible=[r for r in rows if r['included']]
    # Do not silently evaluate an empty or one-class holdout; export exclusions anyway.
    alternatives={};provenance=saved.get('provenance',{}) if saved else {};comparison_error=saved.get('comparison_error','') if save_only else ''
    persist(save_only)
    if not save_only and eligible and am and state['settings']['mode']!='legacy':
        try:
            for kind in ('lr','rf','xgb'):
                if progress:progress(0,0,'Fitting comparison model: '+kind)
                candidate=advanced.model_bank(snapshot.get('phase2')).get(kind)
                if advanced.compatible(candidate,snapshot,state['settings']):alternatives[kind]=candidate;origin='persisted'
                else:alternatives[kind]=advanced.fit(am['samples'],kind);origin='temporary_sorted_refit'
                info=dict(origin=origin,fingerprint=advanced.fingerprint(alternatives[kind]),fit_order=alternatives[kind].get('fit_order','legacy_unspecified'))
                if kind in provenance and provenance[kind]!=info:raise ValueError('Comparison model fingerprint changed; restart validation.')
                provenance[kind]=info
        except Exception as exc:
            comparison_error=str(exc);persist();raise RuntimeError('Comparison model fit failed: '+comparison_error) from exc
    for i,r in enumerate(eligible,1):
        if cancel and cancel():persist(save_only);raise RuntimeError('Validation paused by user.')
        if r.get('category') and not r.get('retry_required'):continue
        if progress:progress(i-1,len(eligible),'Validating · '+r['filename'])
        with TemporaryDirectory() as tmp:
            try:
                # Detect file changes since the leakage scan.
                if hashlib.sha256(Path(r['source']).read_bytes()).hexdigest()!=r['sha256']:
                    raise OSError('Source image changed: '+r['filename'])
                result,_=inspect_file(Path(r['source']),Path(tmp),mode,model,state)
                if result.get('source_sha256')!=r['sha256']:raise OSError('Source disappeared or changed while reading: '+r['filename'])
                from compact_inspection import classify_row
                result=classify_row(result,Path(r['source']),low,high)
                r.update({k:result.get(k,'') for k in ('legacy_category','hybrid_category','hybrid_score','advanced_error','advanced_category','ensemble_category','final_score')})
                category,reason=classify(result,tmp,low,high)
                r['legacy_quality_ok']=bool(result.get('status')=='LOCALIZED' and result.get('geometry_valid') and not result.get('warning') and not result.get('error'))
                r.update(category=category,reason=reason,model_score=result.get('model_score',''),orientation=result.get('orientation',''),status=result.get('status',''),roi_method=result.get('roi_method',''),inspection_issue=bool(result.get('status')!='LOCALIZED' or not result.get('geometry_valid') or result.get('warning') or result.get('error') or (state['settings']['mode'] in ('hybrid','advanced_only','ensemble') and result.get('advanced_error'))))
                detail=json.loads(result.get('advanced_details') or '{}')
                if detail:
                    r['advanced_quality_ok']=bool(r['legacy_quality_ok'] and not result.get('advanced_error') and detail['support']>=state['settings']['min_support']);maxima=detail['maxima'];r.update(edge_score=detail['tools']['edge'],blob_score=detail['tools']['blob'],curvature_score=detail['tools']['curvature'],roi_support=detail['support'],edge_ratio=max(maxima['inward'],.65*maxima['outward']),blob_ratio=maxima['blob_area'],curvature_ratio=maxima['curvature'])
                    ml=detail.get('ml_score');r['ml_score']=ml if ml is not None else ''
                    if state['settings']['mode'] in ('hybrid','advanced_only','ensemble') and detail.get('support',0)<state['settings']['min_support']:r['inspection_issue']=True
                for kind,alternative in alternatives.items():
                    if not detail or result.get('status')!='LOCALIZED' or result.get('error') or result.get('warning') or result.get('advanced_error') or not result.get('geometry_valid') or detail.get('support',0)<state['settings']['min_support']:
                        r[kind+'_category']=CATEGORIES[1];continue
                    val=advanced.model_score(alternative,detail['features']);r[kind+'_score']=val
                    lo,hi=advanced.limits(state['settings'],kind,low,high);r[kind+'_category']=advanced.score_category(val,lo,hi)
                if result.get('error') or result.get('warning'):r['reason']+=' · '+(result.get('error') or result.get('warning'))
            except OSError:
                persist();raise
            except Exception as exc:
                r.update(retry_required=True,category=CATEGORIES[1],legacy_category=CATEGORIES[1],hybrid_category=CATEGORIES[1] if state['settings']['mode']!='legacy' else '',reason=str(exc),status='REVIEW_REQUIRED',inspection_issue=True)
                for kind in alternatives:r[kind+'_category']=CATEGORIES[1]
                if state['settings']['mode']!='legacy':r.update(advanced_category=CATEGORIES[1],ensemble_category=CATEGORIES[1])
        if i%100==0:persist()
        if progress:progress(i,len(eligible),'Evaluating holdout images')
    if any(r.get('retry_required') for r in eligible):
        persist();raise RuntimeError('Inspection exceptions remain. Resume to retry failed images; partial export is available.')
    persist(True)
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    folder=report_folder(root, 'Existing' if state['settings']['mode']=='legacy' else state['settings']['model_type'])
    stats=metrics(rows)
    comparison={}
    for key in ('legacy_category','hybrid_category','lr_category','rf_category','xgb_category','advanced_category','ensemble_category'):
        candidates=[{**r,'category':r[key]} for r in rows if r['included'] and r[key] in CATEGORIES]
        if candidates:comparison[key]=metrics(candidates)
    from sklearn.metrics import roc_auc_score
    for key,score_key in [('legacy_category','model_score'),('lr_category','lr_score'),('rf_category','rf_score'),('xgb_category','xgb_score')]:
        if key not in comparison:continue
        usable=[r for r in rows if r['included'] and r[score_key]!='']
        comparison[key]['roc_auc']=float(roc_auc_score([r['actual']=='NG' for r in usable],[float(r[score_key]) for r in usable])) if len({r['actual'] for r in usable})==2 else None
        comparison[key]['scored']=len(usable)
    by_orientation={}
    for orient in ('TOP','BOTTOM','UNKNOWN'):
        subset=[r for r in rows if r['included'] and (r['orientation'] if r['orientation'] in ('TOP','BOTTOM') else 'UNKNOWN')==orient]
        if not subset:continue
        by_orientation[orient]={'current':metrics(subset)}
        for key in comparison:
            group=[{**r,'category':r[key]} for r in subset if r[key] in CATEGORIES]
            if group:by_orientation[orient][key]=metrics(group)
    # Cell metrics are only computed for complete, unambiguous TOP/BOTTOM pairs with known labels.
    grouped={}
    for r in rows:
        if r['included'] and r['cell_id']:grouped.setdefault(r['cell_id'],[]).append(r)
    cell_rows=[]
    for cid,rs in grouped.items():
        if len(rs)!=2 or {r['orientation'] for r in rs}!={'TOP','BOTTOM'}:continue
        category=max((r['category'] for r in rs),key=CATEGORIES.index);cell_rows.append({'cell_id':cid,'actual':'NG' if any(r['actual']=='NG' for r in rs) else 'OK','category':category,'included':True,'inspection_issue':any(r['inspection_issue'] for r in rs)})
    predicted=[(float(r['ml_score']),int(r['actual']=='NG')) for r in rows if r['included'] and r['ml_score']!='']
    brier=sum((p-y)**2 for p,y in predicted)/len(predicted) if predicted else None
    summary=dict(**stats,comparison=comparison,by_orientation=by_orientation,model_comparison_error=comparison_error,model_provenance=provenance,cell_metrics=metrics(cell_rows),cell_incomplete_or_ambiguous=len(grouped)-len(cell_rows),advanced_ml_brier=brier,advanced_ml_scored=len(predicted),found=len(rows),excluded=sum(not r['included'] for r in rows),unknown_cell_ids=sum(not r['cell_id'] for r in rows if r['included']),
                 valid_two_class=bool(stats['actual_ok'] and stats['actual_ng']), created=datetime.now(timezone.utc).isoformat(),
                 report_run_id=checkpoint.stem, report_local_time=datetime.now().astimezone().isoformat(), recipe_name=snapshot['name'],recipe_revision=snapshot['revision'],model_version=model['version'],model_sha256=recipe.digest(model),settings=snapshot['settings'],advanced_settings=state['settings'],engine=recipe.engine(),
                 note='Image-level candidate evaluation; 95% upper bounds assume independent representative units. LR/RF/XGB comparisons use compatible persisted models when available, otherwise deterministic temporary refits from retained training features only. See model_provenance. Quality gates and model-specific limits apply; hybrid includes geometry. Advanced Only and Ensemble are experimental. Cell metrics include unambiguous complete pairs only. Not production release. Exact hash and known Cell ID overlap excluded; renamed/re-encoded or unknown IDs may evade checks.')
    with (folder/'validation.csv').open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    from compact_inspection import write_csv
    sweep=[]
    for key,score_key in [('legacy_category','model_score'),('lr_category','lr_score'),('rf_category','rf_score'),('xgb_category','xgb_score')]:
        if key not in comparison:continue
        eligible=[r for r in rows if r['included'] and r[key] in CATEGORIES]
        for threshold in sorted(set([i/100 for i in range(5,81,5)]+[low if key=='legacy_category' else advanced.limits(state['settings'],key.split('_')[0],low,high)[0]])):
            hi=high if key=='legacy_category' else advanced.limits(state['settings'],key.split('_')[0],low,high)[1]
            if threshold>=hi:continue
            simulated=[{**r,'category':advanced.score_category(float(r[score_key]),threshold,hi) if r[score_key]!='' and (key!='legacy_category' or r['legacy_quality_ok']) else CATEGORIES[1]} for r in eligible]
            m=metrics(simulated);sweep.append(dict(model=key,normal_threshold=threshold,high_threshold=hi,ng_missed=m['matrix']['NG'][CATEGORIES[0]],ng_total=m['actual_ng'],ok_accepted=m['matrix']['OK'][CATEGORIES[0]],ok_total=m['actual_ok'],manual_review_count=m['manual_review_count'],underkill_upper95=m['underkill_upper95']))
    write_csv(folder/'threshold_sweep.csv',sweep,['model','normal_threshold','high_threshold','ng_missed','ng_total','ok_accepted','ok_total','manual_review_count','underkill_upper95'])
    geometry_sweep=[]; cfg=state['settings']
    # One factor at a time; baseline + 0.75/1.25/1.5/2 times each geometry limit.
    for tool in cfg['tools'] if state['settings']['mode']!='legacy' else []:
        key=tool+'_limit'; base=cfg[key]
        for factor in (.75,1.,1.25,1.5,2.):
            limit=min(1.,base*factor);sim=[]
            for r in rows:
                if not r['included']:continue
                legacy=r['legacy_category'];cat=CATEGORIES[1]
                if legacy==CATEGORIES[2]:cat=legacy
                elif r['advanced_quality_ok']:
                    local=max(max(0.,min(1.,2*float(r[t+'_ratio'])/(limit if t==tool else cfg[t+'_limit'])-1)) for t in cfg['tools'])
                    alo,ahi=advanced.limits(cfg,cfg['model_type'],low,high);ml=float(r['ml_score']) if r['ml_score']!='' else None
                    cat=CATEGORIES[2] if local>=cfg['rule_high'] or ml is not None and ml>=ahi else CATEGORIES[1] if local>=low or ml is not None and ml>=alo or legacy==CATEGORIES[1] else CATEGORIES[0]
                sim.append({**r,'category':cat})
            m=metrics(sim);geometry_sweep.append(dict(tool=tool,limit=limit,factor=factor,ng_missed=m['matrix']['NG'][CATEGORIES[0]],ng_total=m['actual_ng'],ok_high_ng=m['matrix']['OK'][CATEGORIES[2]],ok_accepted=m['matrix']['OK'][CATEGORIES[0]],manual_review_count=m['manual_review_count']))
    write_csv(folder/'geometry_sweep.csv',geometry_sweep,['tool','limit','factor','ng_missed','ng_total','ok_high_ng','ok_accepted','manual_review_count'])

    write_csv(folder/'cell_validation.csv',cell_rows,['cell_id','actual','category','included','inspection_issue'])
    (folder/'metrics.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    (folder/'recipe_used.json').write_bytes(recipe.encode({**snapshot,'storage_version':STORAGE_VERSION,'effective_phase2':state if 'phase2' not in snapshot or state!=snapshot['phase2'] else None,'effective_phase2_sha256':recipe.digest(state)}))
    (folder/'complete.json').write_text(json.dumps(dict(images=len(rows))),encoding='utf-8')
    try:checkpoint.unlink(missing_ok=True)
    except OSError:pass  # Report already completed; cleanup failure does not invalidate it.
    return summary,str(folder)
