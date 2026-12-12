"""Offline validation-only comparison of paired historical scores; no model inference."""
import json,csv,math,hashlib
from pathlib import Path
from collections import Counter
from hybrid_policy import *

def readcsv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(manifest,ml_csv,dl_folder,output,lower=.05,upper=.9,top=None,bottom=None):
    if top is None or bottom is None: raise ValueError("Reference calibration excluded from this development copy")
    manifest=Path(manifest);dl_folder=Path(dl_folder);out=Path(output);audit=json.loads((manifest/'audit.json').read_text(encoding='utf-8'));report=json.loads((dl_folder/'benchmark.json').read_text(encoding='utf-8'))
    if audit.get('status')!='complete' or audit.get('issues') or report.get('status')!='complete' or report.get('split')!='validation':raise ValueError('Completed audited validation only')
    for k in ('audit.json','sources.jsonl','patches.jsonl'):
        if report['manifest'][k]!=sha(manifest/k):raise ValueError('Manifest identity mismatch')
    if any(out.resolve().is_relative_to(Path(p).resolve()) for p in audit['folders'].values()):raise ValueError('Output must be outside dataset folders')
    with (manifest/'sources.jsonl').open(encoding='utf-8') as f: rows=[json.loads(l) for l in f]
    rows=[r for r in rows if r['split']=='validation' and not r['duplicate'] and not r.get('exclusion')]
    def key(r,label):return (r['sha256'],r['cell_id'].upper(),r['orientation'].upper(),r[label].upper())
    expected={key(r,'label') for r in rows};ml=[r for r in readcsv(ml_csv) if r['included'].lower()=='true'];dl=readcsv(dl_folder/'benchmark_scores.csv');m={key(r,'actual'):r for r in ml};d={key(r,'actual'):r for r in dl}
    if len(expected)!=len(rows) or len(m)!=len(ml) or len(d)!=len(dl) or set(m)!=expected or set(d)!=expected:raise ValueError('Exact validation image, label and orientation match required; no Test scoring')
    out.mkdir(parents=True,exist_ok=False);summary=[];detail=[]
    for mode in MODES:
        for k in sorted(expected):
            mr=m[k];dr=d[k];cat=mr['xgb_category'];score=float(mr['xgb_score']) if mr['xgb_score'] else None
            if cat not in (OK,REVIEW,HIGH) or (score is not None and not math.isfinite(score)):raise ValueError('Invalid ML score/category')
            if mr['category']!=cat:raise ValueError('Select the active XGBoost Advanced Only validation report, not another model')
            method='border75_top5' if k[2]=='TOP' else 'p99';s=float(dr[method]);threshold=top if k[2]=='TOP' else bottom
            if not math.isfinite(s):raise ValueError('Invalid DL score')
            routed=route(mode,cat,score,lower,upper);pred,reason=decide(mode,cat,routed,s if routed else None,threshold);detail.append(dict(mode=mode,sha256=k[0],cell_id=k[1],orientation=k[2],actual=k[3],ml_score=score,ml_category=cat,dl_score=s,routed=routed,shadow_candidate=pred,reason=reason))
        rr=[r for r in detail if r['mode']==mode];ok=sum(r['actual']=='OK' for r in rr);ng=len(rr)-ok;accepted=sum(r['actual']=='OK' and r['shadow_candidate']==OK for r in rr);miss=sum(r['actual']=='NG' and r['shadow_candidate']==OK for r in rr);summary.append(dict(mode=mode,images=len(rr),routed=sum(r['routed'] for r in rr),ok_accepted=accepted,ok_acceptance=accepted/ok,underkill=miss,ng_capture=(ng-miss)/ng,flagged=len(rr)-accepted-miss))
    for name,rr in [('hybrid_metrics.csv',summary),('hybrid_scores.csv',detail)]:
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    result=dict(status='complete',images=len(expected),results=summary,ml_csv_sha256=sha(ml_csv),dl_csv_sha256=sha(dl_folder/'benchmark_scores.csv'),thresholds=dict(top=top,bottom=bottom,lower=lower,upper=upper),production_ready=False,note='Historical paired CSV simulation; exact image identity checked, provenance of historical CSV is user-confirmed; same validation thresholds selected previously. No automatic disposition.')
    (out/'hybrid_simulation.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result
