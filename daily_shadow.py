"""Read-only daily workload report, not a yield or unique-cell report."""
import json
from pathlib import Path
from datetime import date
from collections import Counter

def summarize(root,day=None):
    day=day or date.today();prefix='HybridShadow_'+day.strftime('%Y%m%d')+'_';runs=[];skipped=[];totals=Counter();ml=Counter();shadow=Counter()
    for folder in sorted(Path(root).glob(prefix+'*')):
        try:
            r=json.loads((folder/'shadow_summary.json').read_text(encoding='utf-8'))
            if r['status']!='complete':skipped.append(folder.name);continue
            runs.append(folder.name)
            for k in ('images','routed','dl_completed','dl_errors','disagreements','elapsed_seconds'):totals[k]+=r[k]
            ml.update(r['ml_counts']);shadow.update(r['shadow_counts'])
        except (OSError,ValueError,KeyError,TypeError):skipped.append(folder.name)
    return dict(date=str(day),completed_runs=len(runs),runs=runs,excluded_incomplete=skipped,workload=dict(totals),ml_counts=dict(ml),shadow_counts=dict(shadow),note='Run totals, not unique images or cells. Repeated runs count again. No accuracy, yield, or production release claim.')
