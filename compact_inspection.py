"""Storage-independent inspection. Uses unchanged phase 2.2 feature functions."""
import hashlib, json, math, shutil, csv, os
from pathlib import Path
from tempfile import mkdtemp
from datetime import datetime
import cv2, numpy as np
import roi_config as roi
import advanced
from locate import parse_filename, locate_with_method, build_suspicion, render_heatmap_overlay, FIELDS
from classification import CATEGORIES, EXTRA_FIELDS, validate
STORAGE_VERSION = '2.2.1-compact'
RESULT_FIELDS = FIELDS + EXTRA_FIELDS + ['source_sha256','geometry_valid','source_path','legacy_category','hybrid_category','hybrid_score','hybrid_reason','decision_mode','advanced_details','advanced_error','final_score','advanced_category','ensemble_category']
LOW_SPACE_WARNING = 20*10**9
RESERVE = 1024**3

def inspect_file(f, output=None, mode='filename', model=None, phase2=None):
    row = dict(filename=f.name, mode=mode)
    geom = None
    if phase2:row['decision_mode']=phase2['settings']['mode']
    try:
        raw = f.read_bytes()
        row["source_sha256"] = hashlib.sha256(raw).hexdigest()
        try:
            row.update(parse_filename(f))
        except ValueError as e:
            row['warning'] = str(e)
            if mode == 'filename':
                raise
        forced = row.get('filename_orientation') if mode == 'filename' else mode.upper() if mode in ('top', 'bottom') else None
        gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError('unreadable image')
        orient,end,rois,method,attempts=locate_with_method(gray,forced)
        row['roi_method']=method
        row['roi_attempts']=attempts  # Diagnostic only: successful fallback is localized.
        if row.get('filename_orientation') and orient != row['filename_orientation']:
            row['warning'] = '; '.join(filter(None,[row.get('warning'), 'orientation differs from filename']))

        heat, suspects = build_suspicion(gray, rois)
        if model is not None:
            from learning import features, score
            c=roi.model_config(model)
            x = roi.feature_vector(gray, rois, heat,c) if c['merge_corners'] else features(gray, rois, heat)
            row['model_score'] = round(score(model, x), 4)
            # Snapshot of the exact inference calculation; never used for classification.
            try:
                from score_details import explain
                d=explain(model,x)
                if 'active_rois' in model:d.update(roi_config=c)
                row['score_details'] = json.dumps(d, allow_nan=False)
            except (ValueError, TypeError, KeyError, ArithmeticError):
                pass
            row['model_version'] = model['version']
            if 'active_rois' in model and not roi.is_legacy(c):
                visible=np.zeros(gray.shape,np.uint8)
                for parts in roi.groups(c).values():
                    for name in parts:cv2.fillPoly(visible,[rois[name].astype(np.int32)],1)
                suspects=[s for s in suspects if visible[s['bbox'][1]:s['bbox'][1]+s['bbox'][3],s['bbox'][0]:s['bbox'][0]+s['bbox'][2]].any()]
        row.update(
            orientation=orient,
            end_y_px=end,
            status='LOCALIZED' if not row.get('warning') else 'REVIEW_REQUIRED',
            overlay="",
            heatmap="",
            suspect_count=len(suspects),
            max_suspect_score=max([s['score'] for s in suspects], default=0.0),
            top_suspects='; '.join([f"{s['center'][0]},{s['center'][1]}:{s['score']:.2f}" for s in suspects[:5]])
        )
        geom = {
            'orientation': orient,
            'end_y_px': end,
            'image_shape': list(gray.shape),
            'rois': {k: v.tolist() for k, v in rois.items()},
            'suspects': suspects,
        }
        if model and 'active_rois' in model:geom['roi_config']=c
        if phase2 and phase2['settings']['mode']!='legacy':
            try:
                ac=phase2['settings']; detail=advanced.measure(gray,geom,ac,x); detail['settings']=ac
                m=phase2.get('model');detail['ml_score']=advanced.model_score(m,detail['features']) if m else None;detail['ml_type']=m['type'] if m else None;detail['ml_calibrated']=bool(m and m.get('calibration'))
                row['advanced_details']=json.dumps(detail,allow_nan=False,separators=(',',':'));row['decision_mode']=ac['mode'];geom['advanced_boxes']=detail['boxes']
            except Exception as exc:row.update(advanced_error=str(exc),decision_mode=phase2['settings']['mode'])

    except Exception as e:
        row.update(status='REVIEW_REQUIRED', error=str(e), suspect_count=0, max_suspect_score=0.0, top_suspects='')
    row["geometry_valid"] = bool(geom is not None)
    return row, geom


def legacy_classify(row, output, low, high):
    validate(low,high)
    if row.get('error') or row.get('status')!='LOCALIZED' or row.get('warning') or not row.get('geometry_valid'):
        return CATEGORIES[1], 'Inspection error or ROI review required'
    try: s=float(row['model_score'])
    except (KeyError,TypeError,ValueError): return CATEGORIES[1], 'Model score unavailable'
    if not math.isfinite(s) or not 0<=s<=1:return CATEGORIES[1], 'Invalid model score'
    return (CATEGORIES[0] if s<low else CATEGORIES[2] if s>=high else CATEGORIES[1]), 'Score threshold'

def classify(row,output,low,high):
    legacy,reason=legacy_classify(row,output,low,high)
    if row.get('decision_mode')=='hybrid':return advanced.decision(row,low,high,legacy)[:2]
    if row.get('decision_mode')=='advanced_only':return advanced.advanced_decision(row,low,high)[:2]
    if row.get('decision_mode')=='ensemble':return advanced.ensemble_decision(row,low,high,legacy)[:2]
    return legacy,reason

def classify_row(row,source,low,high):
    row=dict(row); category,reason=classify(row,None,low,high)
    legacy,_=legacy_classify(row,None,low,high);row['legacy_category']=legacy
    if row.get('decision_mode') in ('shadow','hybrid','advanced_only','ensemble'):
        hc,hr,hs=advanced.decision(row,low,high,legacy);row.update(hybrid_category=hc,hybrid_reason=hr,hybrid_score=hs if hs is not None else '')
        ac,ar,ascore=advanced.advanced_decision(row,low,high);ec,er,escore=advanced.ensemble_decision(row,low,high,legacy);row.update(advanced_category=ac,ensemble_category=ec)
    mode=row.get('decision_mode'); final=row.get('hybrid_score') if mode=='hybrid' else ascore if mode=='advanced_only' else escore if mode=='ensemble' else row.get('model_score')
    row['final_score']=final if final is not None else ''
    row.update(category=category,classification_reason=reason,ok_threshold=low,high_ng_threshold=high,copied_image='',copy_error='',source_path=str(Path(source).resolve()))
    return row

def source_bytes(path,row):
    raw=Path(path).read_bytes()
    if not row.get('source_sha256') or hashlib.sha256(raw).hexdigest()!=row['source_sha256']:
        raise ValueError('Original missing or changed since inspection; rerun inspection.')
    return raw

def render(path,row,geom,show_roi=True,show_heat=True,show_boxes=True):
    if not geom or not row.get('geometry_valid'):raise ValueError('Inspection geometry unavailable')
    gray=cv2.imdecode(np.frombuffer(source_bytes(path,row),np.uint8),0)
    if gray is None or list(gray.shape)!=geom['image_shape']:raise ValueError('Original image geometry changed')
    rois={k:np.asarray(v,np.int32) for k,v in geom['rois'].items()}
    c=geom.get('roi_config'); display=rois; active_mask=None
    if c:
        grouped=roi.groups(c); display={p:rois[p] for parts in grouped.values() for p in parts}
        active_mask=np.zeros(gray.shape,np.uint8)
        for p in display.values():cv2.fillPoly(active_mask,[p],1)
    if show_heat:
        heat,_=build_suspicion(gray,rois)
        if active_mask is not None:heat=heat*active_mask
        out=render_heatmap_overlay(gray,heat)
    else:out=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    if show_roi:
        for name,p in display.items():
            color=(0,180,255) if name.startswith('corner') else (255,210,0)
            cv2.polylines(out,[p],True,color,max(2,gray.shape[1]//400))
            cx,cy=np.mean(p,axis=0).astype(int)
            cv2.putText(out,(name.replace("corner_","merged_") if c and c["merge_corners"] else name),(int(cx-28),int(cy)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    if show_boxes:
        for i,s in enumerate(geom['suspects'][:5],1):
            x,y,w,h=s['bbox']
            if active_mask is not None and not active_mask[y:y+h,x:x+w].any():continue
            cv2.rectangle(out,(x,y),(x+w,y+h),(30,30,255),2)
            cv2.putText(out,f"S{i}:{s['score']:.2f}",(x,max(18,y-6)),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,255),2,cv2.LINE_AA)
    if show_boxes:
        for b in geom.get('advanced_boxes',[]):
            x,y,w,h=b['bbox'];color={'Edge':(255,80,200),'Blob':(40,180,255),'Curvature':(200,220,70)}.get(b.get('tool'),(255,80,200));cv2.rectangle(out,(x,y),(x+w,y+h),color,2);cv2.putText(out,b.get('tool',''),(max(0,x),max(18,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    return out

def disk_check(folder,required=0,reserve=RESERVE):
    free=shutil.disk_usage(folder).free
    if free<required+reserve:raise OSError(f'Insufficient free space: {free/1e9:.2f} GB available; require {(required+reserve)/1e9:.2f} GB including safety reserve.')
    return free

def write_csv(path,rows,fields):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def write_image(target,raw):
    temp=target.with_name(target.name+".partial")
    try:
        with temp.open("xb") as f:f.write(raw)
        if target.exists():raise FileExistsError(target)
        temp.rename(target)
    finally:
        if temp.exists():temp.unlink()

def load_saved_report(csv_path):
    folder=Path(csv_path).resolve().parent
    if not (folder/"complete.json").is_file():raise ValueError("Report is incomplete or is not a Phase 2.2.1 report.")
    status=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    if status.get("storage_version")!=STORAGE_VERSION:raise ValueError("Unsupported report format")
    with Path(csv_path).open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    geometry=json.loads((folder/"geometry.json").read_text(encoding="utf-8"))
    if len(rows)!=status.get("images") or len({r["filename"] for r in rows})!=len(rows):raise ValueError("Report row count mismatch")
    for r in rows:
        r["geometry_valid"]=r["geometry_valid"]=="True"
        if r["category"] not in CATEGORIES or Path(r["filename"]).name!=r["filename"] or not Path(r["source_path"]).is_absolute():raise ValueError("Invalid report row")
        if r["geometry_valid"] and r["filename"] not in geometry:raise ValueError("Missing report geometry")
    return rows,folder,geometry

def export_images(folder,rows,geometry,categories,original,overlay,fmt,progress=None,reserve=RESERVE):
    folder=Path(folder); disk_check(folder,reserve=reserve)
    run=Path(mkdtemp(prefix='export_',dir=folder)); report=[]
    chosen=[r for r in rows if r['category'] in categories]
    for i,r in enumerate(chosen,1):
        n=r['filename']; src=Path(r['source_path']); dest=run/r['category']; dest.mkdir(exist_ok=True)
        entry=dict(filename=n,category=r['category'],original='',overlay='',error='')
        try:
            # Never export a different source under an old inspection result.
            raw=source_bytes(src,r)
            if original:
                disk_check(run,len(raw),reserve); target=dest/n
                write_image(target,raw)
                entry['original']=str(target.relative_to(run))
            if overlay:
                img=render(src,r,geometry.get(n)); ext='.jpg' if fmt=='jpg' else '.png'
                ok,encoded=cv2.imencode(ext,img,[cv2.IMWRITE_JPEG_QUALITY,90] if fmt=='jpg' else [cv2.IMWRITE_PNG_COMPRESSION,3])
                if not ok:raise ValueError('Overlay encoding failed')
                disk_check(run,encoded.nbytes,reserve); target=dest/(n+'.inspection'+ext)
                write_image(target,encoded.tobytes())
                entry['overlay']=str(target.relative_to(run))
        except Exception as e:entry['error']=str(e)
        report.append(entry)
        if progress and (i%20==0 or i==len(chosen)):progress(i,len(chosen),'Exporting selected results')
        # Stop on low disk space, but record remaining files as not exported.
        if shutil.disk_usage(run).free<reserve:
            report.extend(dict(filename=x['filename'],category=x['category'],original='',overlay='',error='Not exported: disk safety reserve') for x in chosen[i:]); break
    write_csv(run/'export.csv',report,['filename','category','original','overlay','error'])
    return str(run),len(report),sum(bool(r['error']) for r in report)
