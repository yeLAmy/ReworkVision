"""Offline candidate classification and non-destructive export."""
import math, shutil, csv
from pathlib import Path
from datetime import datetime
from tempfile import mkdtemp

CATEGORIES=('OK Candidate','Need Review','High NG Candidate')
EXTRA_FIELDS=['category','classification_reason','ok_threshold','high_ng_threshold','copied_image','copy_error']

def validate(low, high):
    if not (0 <= low < high <= 1): raise ValueError('Require 0 <= OK threshold < High NG threshold <= 1')

def classify(row, output, low, high):
    validate(low,high)
    if row.get('error') or row.get('status')!='LOCALIZED' or row.get('warning'):
        return CATEGORIES[1], 'Inspection error or ROI review required'
    if not all(row.get(k) and (Path(output)/row[k]).is_file() for k in ('overlay','heatmap')):
        return CATEGORIES[1], 'Missing inspection overlay'
    try: s=float(row['model_score'])
    except (KeyError,TypeError,ValueError): return CATEGORIES[1], 'Model score unavailable'
    if not math.isfinite(s) or not 0<=s<=1:return CATEGORIES[1], 'Invalid model score'
    return (CATEGORIES[0] if s<low else CATEGORIES[2] if s>=high else CATEGORIES[1]), 'Score threshold'

def new_export(output):
    root=Path(output)/'classified'; root.mkdir(parents=True,exist_ok=True)
    run=Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=root))
    for c in CATEGORIES:(run/c).mkdir()
    return run

def export_one(row, source, output, run, low, high):
    row=dict(row); category,reason=classify(row,output,low,high)
    row.update(category=category,classification_reason=reason,ok_threshold=low,high_ng_threshold=high,copied_image='',copy_error='')
    target=run/category/Path(source).name
    try:
        shutil.copy2(source,target); row['copied_image']=str(target.relative_to(output))
    except OSError as e:
        row['copy_error']=str(e)
        if target.exists():
            try:target.unlink()
            except OSError:pass
    return row

def write_manifest(run, rows, fields):
    with (run/'classification.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields+EXTRA_FIELDS); w.writeheader(); w.writerows(rows)
