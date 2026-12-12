"""Offline replay of completed validation scores. Never trains or modifies recipes."""
import csv, json, math, itertools
from pathlib import Path
from collections import Counter, defaultdict
import advanced
from classification import CATEGORIES as C

def flag(v):return str(v).lower()=='true'
def number(v):
    try:
        x=float(v);return x if math.isfinite(x) else None
    except (ValueError,TypeError):return None

def load(folder):
    folder=Path(folder);m=json.loads((folder/'metrics.json').read_text(encoding='utf-8-sig'))
    with (folder/'validation.csv').open(encoding='utf-8-sig',newline='') as f:allrows=list(csv.DictReader(f))
    rows=[r for r in allrows if flag(r['included'])]
    if len(allrows)!=m['found'] or len(rows)!=m['evaluated'] or Counter(r['actual'] for r in rows)!=Counter(OK=m['actual_ok'],NG=m['actual_ng']):raise ValueError('Incomplete or mismatched validation report')
    if not m['actual_ok'] or not m['actual_ng']:raise ValueError('Both actual classes required')
    if any(flag(r.get('retry_required')) for r in rows):raise ValueError('Unresolved inspection exceptions')
    if len({r['sha256'] for r in rows})!=len(rows):raise ValueError('Duplicate included image hashes')
    if Counter((r['actual'],r['category']) for r in rows)!=Counter({(a,c):n for a,d in m['matrix'].items() for c,n in d.items() if n}):raise ValueError('CSV and metrics classification mismatch')
    return rows,m

def classify(r,kind,lo,hi):
    key='model_score' if kind=='legacy' else kind+'_score'
    if not flag(r.get('legacy_quality_ok' if kind=='legacy' else 'advanced_quality_ok')):return C[1]
    return advanced.score_category(number(r.get(key)),lo,hi)

def simulate(r,m,mode,kind,lo,hi,limits=None):
    base=m['settings'];cfg=m['advanced_settings'];legacy=classify(r,'legacy',base['low'],base['high']);primary=classify(r,kind,lo,hi)
    if mode=='single':return primary
    if mode=='ensemble':return max((legacy,primary),key=C.index)
    if mode=='rf_xgb':
        other='rf' if kind=='xgb' else 'xgb'; a,b=advanced.limits(cfg,other,base['low'],base['high']);return max((primary,classify(r,other,a,b)),key=C.index)
    if mode!='hybrid':raise ValueError('Unknown simulation mode')
    if legacy==C[2]:return legacy
    if not flag(r.get('advanced_quality_ok')) or not cfg['tools']:return C[1]
    scores=[]
    for t in cfg['tools']:
        val=number(r.get(t+'_ratio'))
        if val is None:return C[1]
        scores.append(max(0.,min(1.,2*val/(limits or cfg)[t+'_limit']-1)))
    local=max(scores)
    if local>=cfg['rule_high'] or primary==C[2]:return C[2]
    if local>=base['low'] or primary==C[1] or legacy==C[1]:return C[1]
    return C[0]

def summarize(rows,cats):
    c=Counter((r['actual'],p) for r,p in zip(rows,cats));return dict(ng_missed=c['NG',C[0]],ng_high=c['NG',C[2]],ok_high=c['OK',C[2]],ok_accepted=c['OK',C[0]],review=c['OK',C[1]]+c['NG',C[1]],manual=len(rows)-c['OK',C[0]]-c['NG',C[0]])

def sweep(rows,m,kind,mode='single'):
    return [dict(normal=lo,high=hi,**summarize(rows,[simulate(r,m,mode,kind,lo,hi) for r in rows])) for lo in (.05,.10,.15,.18,.20,.22,.23,.25,.30,.35,.40) for hi in (.60,.70,.80,.85,.90,.95) if lo<hi]

def geometry(rows,m,kind,lo,hi):
    cfg=m['advanced_settings'];tools=tuple(cfg['tools']);out=[]
    for factors in itertools.product((1.,1.25,1.5,2.),repeat=len(tools)):
        limits={t+'_limit':min(1.,cfg[t+'_limit']*f) for t,f in zip(tools,factors)}
        out.append(dict(**limits,**summarize(rows,[simulate(r,m,'hybrid',kind,lo,hi,limits) for r in rows])))
    return out

def critical(rows,m,kind,lo,hi,mode):
    out=[]
    for r in rows:
        if r['actual']!='NG':continue
        score=number(r.get('model_score' if kind=='legacy' else kind+'_score'))
        cat=simulate(r,m,mode,kind,lo,hi)
        out.append(dict(cell_id=r['cell_id'],orientation=r['orientation'],score=score,margin=None if score is None else score-lo,category=cat,rf=r.get('rf_score'),xgb=r.get('xgb_score'),source=r['source'],filename=r['filename']))
    return sorted(out,key=lambda x:(x['margin'] is not None,x['margin'] or 0))

def pairs(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['cell_id'] or 'UNKNOWN:'+r['sha256']].append(r)
    out=[]
    for cid,rs in groups.items():
        counts=Counter(r['orientation'] for r in rs);complete=counts=={'TOP':1,'BOTTOM':1} and not cid.startswith('UNKNOWN:')
        out.append(dict(cell_id=cid,top=counts['TOP'],bottom=counts['BOTTOM'],other=len(rs)-counts['TOP']-counts['BOTTOM'],actual='NG' if any(r['actual']=='NG' for r in rs) else 'OK',status='Complete' if complete else 'Incomplete / ambiguous'))
    return sorted(out,key=lambda r:(r['status']=='Complete',r['actual']!='NG',r['cell_id']))
