"""Experimental geometry tools. Scores are screening heuristics, not probabilities/specs."""
import hashlib, json, math
from pathlib import Path
from functools import lru_cache
import cv2, numpy as np
import roi_config as roi
from classification import CATEGORIES
TOOLS=('edge','blob','curvature')
MEAS=('inward','outward','length','area','damage_count','blob_area','blob_contrast','blob_length','blob_width','blob_count','curvature','curvature_count','roughness','support')
FEATURES=[f'{n}.{k}' for n in roi.NAMES for k in MEAS]+['max.'+k for k in MEAS]+[f'{n}.intensity.{k}' for n in roi.NAMES for k in ('p99','p999','mean','ratio')]
DEFAULT={'mode':'shadow','tools':list(TOOLS),'edge_limit':.023,'blob_limit':.010,'curvature_limit':.006,'rule_high':.95,'min_support':.60,'workers':2,'model_type':'rf','use_intensity':True,'model_thresholds':{}}
@lru_cache(maxsize=1)
def signature():
    root=Path(__file__).parent;h=hashlib.sha256()
    for n in ('advanced.py','compact_inspection.py','run_checkpoint.py'):h.update(n.encode());h.update((root/n).read_bytes())
    return h.hexdigest()
def settings(doc=None):return {**DEFAULT,**((doc or {}).get('phase2',{}).get('settings',{}))}
def validate_config(c):
    if c['mode'] not in ('legacy','shadow','hybrid','advanced_only','ensemble') or not set(c['tools'])<=set(TOOLS) or len(set(c['tools']))!=len(c['tools']):raise ValueError('Invalid advanced configuration')
    for k in ('edge_limit','blob_limit','curvature_limit','rule_high','min_support'):
        if not 0<float(c[k])<=1:raise ValueError('Invalid '+k)
    if type(c.get('use_intensity')) is not bool:raise ValueError('Invalid intensity feature setting')
    if c['model_type'] not in ('lr','rf','xgb') or type(c['workers']) is not int or not 1<=c['workers']<=4:raise ValueError('Invalid model/workers')
    for k,v in c.get('model_thresholds',{}).items():
        if k not in ('lr','rf','xgb') or not isinstance(v,(list,tuple)) or len(v)!=2 or not 0<=float(v[0])<float(v[1])<=1:raise ValueError('Invalid model thresholds')

def limits(c,kind,low,high):
    return tuple(c.get('model_thresholds',{}).get(kind,(low,high)))

def model_bank(state):
    bank=dict((state or {}).get('models',{})); m=(state or {}).get('model')
    if m:bank[m['type']]=m
    return bank

def compatible(m,doc,c):
    import recipe
    return bool(m and m.get('legacy_hash')==recipe.digest(doc['model']) and m.get('tools')==c['tools'] and m.get('use_intensity')==c['use_intensity'] and m.get('direction')==doc['settings']['mode'])

def fingerprint(m):
    import recipe
    return recipe.digest({k:v for k,v in m.items() if k!='trained_at'}) if m else None

def make_state(c,model=None,previous=None):
    validate_config(c); bank=model_bank(previous)
    if model:bank[model['type']]=model
    return {'engine':signature(),'settings':c,'model':bank.get(c['model_type'],model),'models':bank} if bank else {'engine':signature(),'settings':c,'model':None}

def check_state(s):
    if s['engine'] not in (signature(),'5bf5d54dae1bcc8e1909caed1e8f7f686b579ccf1493583b65d0f61a2d766c5f','8fefed52949df6937be7405316163c5e493f37c72c27eb4b48119d68597697e9'):raise ValueError('Advanced engine differs; use matching application version')
    validate_config(s['settings']); m=s.get('model')
    for kind,other in s.get('models',{}).items():
        if kind!=other.get('type'):raise ValueError('Invalid model bank key')
        if other!=m:check_state({'engine':s['engine'],'settings':s['settings'],'model':other})
    if m:
        if m['features']!=FEATURES or m['type'] not in ('lr','rf','xgb'):raise ValueError('Incompatible advanced model')
        for k,v in m['samples'].items():
            if len(k)!=64 or len(v['x'])!=len(FEATURES) or not np.isfinite(v['x']).all() or v['y'] not in (0,1) or not isinstance(v['filename'],str):raise ValueError('Invalid advanced training sample')
        if {v['y'] for v in m['samples'].values()}!={0,1}:raise ValueError('Advanced model requires both classes')
        if m['type']=='lr':
            for key in ('mean','std','weights'):
                a=np.asarray(m[key],dtype=float)
                if a.shape!=(len(FEATURES),) or not np.isfinite(a).all() or (key=='std' and (a<=0).any()):raise ValueError('Invalid advanced coefficients')
            if not math.isfinite(m['bias']):raise ValueError('Invalid advanced bias')
        elif m['type']=='rf':
            if not m['trees']:raise ValueError('Empty forest')
            for t in m['trees']:
                n=len(t['left']);
                if not n or any(len(t[k])!=n for k in ('right','feature','threshold','prob')) or any(not 0<=v<=1 for v in t['prob']):raise ValueError('Invalid tree')
                for i,(left,right,feature) in enumerate(zip(t['left'],t['right'],t['feature'])):
                    if left<0 and right<0:continue
                    if not (i<left<n and i<right<n and 0<=feature<len(FEATURES)):raise ValueError('Invalid tree branch')
        elif not isinstance(m.get('native'),str):raise ValueError('Invalid XGBoost JSON')
        cal=m.get('calibration')
        if cal and (not math.isfinite(cal['slope']) or cal['slope']<=0 or not math.isfinite(cal['bias'])):raise ValueError('Invalid calibration coefficients')

def measure(gray,geom,c,intensity):
    # Normalize distances to estimated cell width, not arbitrary resolution. Sample actual signed gradient in narrow local strips.
    rois={k:np.asarray(v,dtype=float) for k,v in geom['rois'].items()}; h,w=gray.shape
    span=max(1.,abs(rois['right'][:,0].mean()-rois['left'][:,0].mean())); top=geom['orientation']=='TOP'
    cfg=geom.get('roi_config') or roi.config(); groups=roi.groups(cfg); results={}; boxes=[]
    def one(name):
        p=rois[name]; side=name in ('left','right'); corner=name.startswith('corner'); a=gray
        # Corner strips use vertical reference extended from side, not the broad square's unrelated edges.
        if corner:
            key=name.split('_')[1]; base=rois[key]; side=True
            lo=max(0,int(p[:,1].min())); hi=min(h-1,int(p[:,1].max())); sign=1 if key=='left' else -1
            lo=max(lo,geom['end_y_px']+int(.012*span)) if top else lo; hi=hi if top else min(hi,geom['end_y_px']-int(.012*span))
            ref0=base[:2,0].mean(); ref1=base[2:,0].mean(); y0=base[0,1]; y1=base[2,1]
        elif side:
            lo=int(p[:,1].min());hi=int(p[:,1].max());sign=1 if name=='left' else -1
            ref0=p[:2,0].mean();ref1=p[2:,0].mean();y0=p[0,1];y1=p[2,1]
            if top:lo+=int(.012*span)
            else:hi-=int(.012*span)
        else:
            a=gray.T;lo=int(p[:,0].min());hi=int(p[:,0].max());sign=1 if top else -1;ref0=ref1=float(geom['end_y_px']);y0=lo;y1=hi
        step=max(1,round(span/350)); t=np.arange(lo,hi+1,step,dtype=int); radius=max(4,round(.035*span))
        if len(t)<5:return dict.fromkeys(MEAS,0.),[]
        ref=ref0+(ref1-ref0)*(t-y0)/max(1,y1-y0); centers=np.rint(ref).astype(int)
        offsets=np.arange(-radius,radius+1); xs=centers[:,None]+offsets; valid=(xs>=1)&(xs<a.shape[1]-1)
        xs=np.clip(xs,1,a.shape[1]-2); strip=a[t[:,None],xs].astype(np.float32)
        grad=sign*(a[t[:,None],xs+1].astype(np.float32)-a[t[:,None],xs-1].astype(np.float32));grad[~valid]=-1e6
        # Slight preference for reference boundary; large damage still possible within search band.
        idx=np.argmax(grad-.10*np.abs(offsets),axis=1); strength=grad[np.arange(len(t)),idx]; good=strength>=12
        d=sign*(xs[np.arange(len(t)),idx]-ref); d=np.where(good,d,np.nan); support=float(good.mean())
        if good.sum()<5:return {**dict.fromkeys(MEAS,0.),'support':support},[]
        # Median filter on interpolated track, but no fabricated measurements on missing rows.
        smooth=np.interp(np.arange(len(t)),np.flatnonzero(good),d[good]); smooth=np.median(np.stack([np.roll(smooth,k) for k in (-1,0,1)]),axis=0);smooth[0]=d[good][0];smooth[-1]=d[good][-1]
        delta=np.where(good,smooth,0); absd=np.abs(delta); event=good&(absd>max(2,.004*span)); runs=np.split(np.flatnonzero(event),np.where(np.diff(np.flatnonzero(event))!=1)[0]+1); length=max((len(r)*step for r in runs),default=0); damage_count=sum(len(r)>=2 for r in runs)
        # Dark response strictly on expected inside strip; local blackhat and contrast suppress global illumination variation.
        inner=(offsets*sign>=max(2,int(.003*span)))&(offsets*sign<=int(.027*span)); patch=strip[:,inner].astype(np.uint8)
        blob_area=contrast=blob_length=blob_width=blob_count=0.; local_boxes=[]
        if patch.shape[1]>=3:
            k=max(3,min(15,(round(span*.012)|1))); bh=cv2.morphologyEx(patch,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
            mask=(bh>=18).astype(np.uint8); count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
            if count>1:
                j=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])); bx,by,bw,bhgt,area=map(int,stats[j]); blob_area=float(area*step/span**2); contrast=float(np.percentile(bh[labels==j],95)/255.);blob_length=bhgt*step/span;blob_width=bw/span;blob_count=float(sum(stats[1:,cv2.CC_STAT_AREA]>=4))
                if 'blob' in c['tools'] and blob_area>=c['blob_limit']*.8 and contrast>.25:
                    ylo=int(t[by]);yhi=int(t[min(len(t)-1,by+bhgt-1)])+step;offs=offsets[inner][bx:bx+bw]; xlo=int(np.min(centers[by:by+bhgt])+min(offs));xhi=int(np.max(centers[by:by+bhgt])+max(offs))+1
                    box=[xlo,ylo,xhi-xlo,yhi-ylo] if side else [ylo,xlo,yhi-ylo,xhi-xlo];local_boxes.append({'bbox':box,'tool':'Blob'})
        second=np.abs(np.diff(smooth,2)); valid2=good[:-2]&good[1:-1]&good[2:]; cur=float(np.percentile(second[valid2],95)/span) if valid2.any() else 0.
        rough=float(np.mean(np.abs(np.diff(smooth))[good[:-1]&good[1:]])/span) if (good[:-1]&good[1:]).any() else 0.
        m=dict(inward=float(max(0,np.max(delta))/span),outward=float(max(0,-np.min(delta))/span),length=float(length/span),area=float(np.sum(absd)*step/span**2),damage_count=float(damage_count),blob_area=blob_area,blob_contrast=contrast,blob_length=blob_length,blob_width=blob_width,blob_count=blob_count,curvature=cur,curvature_count=float(np.sum(valid2 & (second/span>.003))),roughness=rough,support=support)
        j=int(np.argmax(absd)); x=int(centers[j]); y=int(t[j]); box=[max(0,x-radius),max(0,y-2*step),2*radius+1,4*step+1] if side else [max(0,y-2*step),max(0,x-radius),4*step+1,2*radius+1]
        if 'edge' in c['tools'] and max(m['inward'],m['outward']*.65)>=c['edge_limit']*.65:
            # Span the full contiguous suspect section containing the strongest deviation.
            relevant=next((r for r in runs if j in r),np.array([j])); a0=int(t[max(0,int(relevant[0])-1)]);a1=int(t[min(len(t)-1,int(relevant[-1])+1)])+1
            lo=int(np.min(centers[relevant]))-radius;hi=int(np.max(centers[relevant]))+radius+1
            box=[lo,a0,hi-lo,a1-a0] if side else [a0,lo,a1-a0,hi-lo];local_boxes.append({'bbox':box,'tool':'Edge'})
        if 'curvature' in c['tools'] and valid2.any() and cur>=c['curvature_limit']*.8:
            k=int(np.argmax(np.where(valid2,second,-1)))+1; xx=int(centers[k]);yy=int(t[k]);box=[xx-radius,yy-3*step,2*radius+1,6*step+1] if side else [yy-3*step,xx-radius,6*step+1,2*radius+1];local_boxes.append({'bbox':box,'tool':'Curvature'})
        return m,local_boxes
    for name,parts in groups.items():
        vals=[one(p) for p in parts]; m={k:(min(v[0][k] for v in vals) if k=='support' else max(v[0][k] for v in vals)) for k in MEAS};results[name]=m
        for v,b in vals:boxes.extend(b)
    maxima={k:(min(v[k] for v in results.values()) if k=='support' else max(v[k] for v in results.values())) for k in MEAS}
    # Ratios reach 1 at experimental limits; no probability claim.
    # The initial limits are exploratory, selected to avoid universal saturation on the supplied training examples.
    # Scores are local response indices, not probabilities. Inward damage receives priority over outward waviness.
    ramp=lambda x:float(np.clip((x-.5)/.5,0,1))
    scores={'edge':ramp(max(maxima['inward'],.65*maxima['outward'])/c['edge_limit']), 'blob':ramp(maxima['blob_area']/c['blob_limit']), 'curvature':ramp(maxima['curvature']/c['curvature_limit'])}
    active=[scores[k] for k in c['tools']]; rule=max(active,default=0.)
    # Excluded tools do not contribute features to the advanced model.
    active_meas={'support'}
    if 'edge' in c['tools']:active_meas.update(('inward','outward','length','area','damage_count'))
    if 'blob' in c['tools']:active_meas.update(('blob_area','blob_contrast','blob_length','blob_width','blob_count'))
    if 'curvature' in c['tools']:active_meas.update(('curvature','curvature_count','roughness'))
    feature=[results.get(n,{}).get(k,0.) if k in active_meas else 0. for n in roi.NAMES for k in MEAS]+[maxima[k] if k in active_meas else 0. for k in MEAS]+[float(v) if c['use_intensity'] and keep else 0. for v,keep in zip(intensity,roi.active_mask(cfg))]
    return {'measurements':results,'maxima':maxima,'tools':scores,'rule_score':rule,'support':maxima['support'],'features':feature,'boxes':boxes,'cell_width_px':span}

def raw_model_score(m,x):
    if not m:return None
    x=np.asarray(x,dtype=float)
    if m['type']=='lr':
        z=(x-np.asarray(m['mean']))/np.asarray(m['std']); logit=float(z@np.asarray(m['weights'])+m['bias']);return float(1/(1+np.exp(-np.clip(logit,-40,40))))
    if m['type']=='rf':
        scores=[]
        for t in m['trees']:
            i=0
            for _ in range(len(t['left'])):
                if t['left'][i]<0:break
                i=t['left'][i] if x[t['feature'][i]]<=t['threshold'][i] else t['right'][i]
            else:raise ValueError('Invalid tree cycle')
            scores.append(t['prob'][i])
        return float(np.mean(scores))
    # Native XGBoost JSON model; lazy cached reconstruction, no pickle.
    return _booster(m['native']).inplace_predict(x.astype(np.float32)[None,:]).item()
def model_score(m,x):
    raw=raw_model_score(m,x)
    if raw is None:return None
    cal=m.get('calibration')
    if cal:
        p=float(np.clip(raw,1e-6,1-1e-6));z=math.log(p/(1-p))*cal['slope']+cal['bias'];return float(1/(1+np.exp(-np.clip(z,-40,40))))
    return raw

@lru_cache(maxsize=2)
def _booster(native):
    import xgboost as xgb
    b=xgb.Booster(); b.load_model(bytearray(native.encode()));b.set_param({'nthread':1});return b

def fit(samples,kind):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    samples={k:samples[k] for k in sorted(samples)}
    x=np.asarray([s['x'] for s in samples.values()]);y=np.asarray([s['y'] for s in samples.values()]);
    if set(y)!={0,1}:raise ValueError('Both classes required for advanced training')
    import sklearn
    m={'type':kind,'features':FEATURES,'samples':samples,'fit_order':'sha256_sorted_v1','training_runtime':{'sklearn':sklearn.__version__,'numpy':np.__version__}}
    if kind=='lr':
        mean=x.mean(0);std=np.maximum(x.std(0),1e-6);clf=LogisticRegression(class_weight='balanced',random_state=42,max_iter=1000).fit((x-mean)/std,y);m.update(mean=mean.tolist(),std=std.tolist(),weights=clf.coef_[0].tolist(),bias=float(clf.intercept_[0]))
    elif kind=='rf':
        clf=RandomForestClassifier(n_estimators=80,max_depth=8,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1).fit(x,y);m['trees']=[]
        for e in clf.estimators_:
            t=e.tree_;v=t.value[:,0,:];m['trees'].append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),prob=(v[:,1]/np.maximum(v.sum(1),1e-12)).tolist()))
    else:
        import xgboost as xgb
        m['training_runtime']['xgboost']=xgb.__version__;clf=xgb.XGBClassifier(n_estimators=80,max_depth=3,learning_rate=.08,n_jobs=1,random_state=42,scale_pos_weight=float((y==0).sum()/(y==1).sum())).fit(x,y);m['native']=clf.get_booster().save_raw(raw_format='json').decode()
    return m

def score_category(score,low,high):
    if score is None or not math.isfinite(float(score)) or not 0<=float(score)<=1:return CATEGORIES[1]
    return CATEGORIES[0] if score<low else CATEGORIES[2] if score>=high else CATEGORIES[1]

def advanced_decision(row,low,high):
    try:
        d=json.loads(row.get('advanced_details') or '{}'); c=d['settings']; s=d.get('ml_score');kind=d.get('ml_type')
        if row.get('status')!='LOCALIZED' or row.get('warning') or row.get('error') or row.get('advanced_error') or not row.get('geometry_valid') or d['support']<c['min_support'] or kind!=c['model_type'] or s is None:
            return CATEGORIES[1],'Advanced model or inspection support unavailable',None
        lo,hi=limits(c,kind,low,high)
        if not math.isfinite(float(s)) or not 0<=float(s)<=1:return CATEGORIES[1],'Invalid advanced score',None
        return score_category(s,lo,hi),'Advanced ML threshold',s
    except (KeyError,ValueError,TypeError):return CATEGORIES[1],'Advanced result unavailable',None

def ensemble_decision(row,low,high,legacy):
    cat,reason,s=advanced_decision(row,low,high)
    if s is None:return (CATEGORIES[2] if legacy==CATEGORIES[2] else CATEGORIES[1]),reason,None
    # Conservative agreement for OK; preserve either model's high-risk flag.
    return max((legacy,cat),key=CATEGORIES.index),'Ensemble: most conservative ML category',max(float(row['model_score']),s)

def decision(row,low,high,legacy):
    # Never allow hybrid to downgrade a legacy candidate or missing/uncertain inspection.
    try:
        d=json.loads(row.get('advanced_details') or '{}');c=d['settings']; s=max(float(row['model_score']),float(d['rule_score']),float(d.get('ml_score') or 0.))
        if legacy==CATEGORIES[2]:return legacy,'Legacy high NG',s
        if row.get('status')!='LOCALIZED' or row.get('warning') or row.get('error') or not row.get('geometry_valid') or d['support']<c['min_support'] or not c['tools'] or row.get('advanced_error'):return CATEGORIES[1],'Inspection support insufficient',s
        alo,ahi=limits(c,d.get('ml_type'),low,high)
        if d['rule_score']>=c['rule_high'] or (d.get('ml_score') is not None and d['ml_score']>=ahi):return CATEGORIES[2],'Experimental local/ML rule',s
        if d['rule_score']>=low or (d.get('ml_score') is not None and d['ml_score']>=alo) or legacy==CATEGORIES[1]:return CATEGORIES[1],'Experimental review',s
        return CATEGORIES[0],'All enabled scores below review limit',s
    except (KeyError,ValueError,TypeError):return (legacy if legacy==CATEGORIES[2] else CATEGORIES[1]),'Advanced result unavailable',None

def cells(rows):
    groups={}
    for r in rows:
        cell=r.get('cell_id');key=str(cell).upper() if cell else 'UNKNOWN:'+r['filename'];groups.setdefault(key,[]).append(r)
    result=[]
    for cell,rs in groups.items():
        views={v:[r for r in rs if r.get('orientation')==v] for v in ('TOP','BOTTOM')}; cats=[r['category'] for r in rs];missing=[v for v in views if not views[v]]
        category=CATEGORIES[2] if CATEGORIES[2] in cats else CATEGORIES[1] if missing or CATEGORIES[1] in cats or cell.startswith('UNKNOWN:') or any(len(v)>1 for v in views.values()) else CATEGORIES[0]
        def best(v):
            values=[r.get('final_score',r.get('hybrid_score') if r.get('decision_mode')=='hybrid' else r.get('model_score')) for r in views[v]]
            return max((float(s) for s in values if s not in ('',None)),default='')
        result.append(dict(cell_id=cell,top_score=best('TOP'),bottom_score=best('BOTTOM'),images=len(rs),missing_views=';'.join(missing),category=category))
    return result

def train_folders(ok,ng,doc,progress=None,checkpoint=None):
    """Bounded parallel extraction; checkpoints contain features, not images.
    Only checkpoint entries matching the current folders' hashes/labels are reused.
    """
    import compact_inspection as compact
    import recipe, os, tempfile, time
    from datetime import datetime, timezone
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    from locate import image_files
    c=settings(doc); legacy=doc['model']; fingerprint=recipe.digest(legacy)
    previous=doc.get('phase2',{}).get('model'); data=dict(previous['samples']) if previous and previous.get('legacy_hash')==fingerprint and previous.get('tools')==c['tools'] and previous.get('use_intensity')==c['use_intensity'] and previous.get('direction')==doc['settings']['mode'] else {}
    meta=dict(engine=signature(),legacy_hash=fingerprint,tools=c['tools'],use_intensity=c['use_intensity'],direction=doc['settings']['mode'],min_support=c['min_support'])
    cached={}; checkpoint=Path(checkpoint) if checkpoint else None
    if checkpoint and checkpoint.exists():
        try:
            payload=json.loads(checkpoint.read_text(encoding='utf-8'))
            if payload['meta']==meta:cached=payload['samples']
        except (OSError,ValueError,KeyError,TypeError):pass
    files=[(p,label) for folder,label in ((ok,0),(ng,1)) if folder for p in image_files(folder)]; seen={}; skipped=[]; tasks=[]; extracted={}
    if not files:raise ValueError('No training images found')
    last=0.
    def tick(i,n,stage,force=False):
        nonlocal last
        now=time.monotonic()
        if progress and (force or now-last>=.15):progress(i,n,stage);last=now
    # Verify all labels before modifying checkpoint or committing a recipe.
    for i,(p,y) in enumerate(files,1):
        tick(i-1,len(files),'Checking training files · '+p.name)
        try:key=hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError as exc:skipped.append(f'{p.name}: {exc}');continue
        if (key in seen and seen[key]!=y) or (key in data and data[key]['y']!=y) or (key in legacy['samples'] and legacy['samples'][key]['y']!=y):raise ValueError('Conflicting labels: '+p.name)
        if key in seen:continue
        seen[key]=y
        if key in data:continue
        old=cached.get(key)
        if old and old.get('y')==y and len(old.get('x',[]))==len(FEATURES) and np.isfinite(old['x']).all():
            data[key]=extracted[key]={**old,'filename':p.name};continue
        tasks.append((p,y,key))
    def persist():
        if checkpoint is None:return
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=checkpoint.parent,suffix='.tmp');os.close(fd)
        try:
            Path(tmp).write_bytes(recipe.encode({'meta':meta,'samples':extracted}));os.replace(tmp,checkpoint)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    def task(item):
        p,y,key=item
        r,g=compact.inspect_file(p,None,doc['settings']['mode'],legacy,make_state({**c,'mode':'shadow'}))
        try:
            if r.get('source_sha256')!=key:raise ValueError('Source changed during training')
            d=json.loads(r['advanced_details'])
            if r['status']!='LOCALIZED' or d['support']<c['min_support']:raise ValueError('Inspection support insufficient')
            return key,{'x':d['features'],'y':y,'filename':p.name},None
        except (KeyError,ValueError,TypeError) as exc:return key,None,f'{p.name}: {exc}'
    cv2.setNumThreads(1);workers=c['workers'];pending=deque();it=iter(tasks)
    tick(0,len(tasks),'Extracting geometry features',True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def fill():
            while len(pending)<workers*2:
                item=next(it,None)
                if item is None:break
                pending.append((item,pool.submit(task,item)))
        fill();i=0
        while pending:
            item,future=pending.popleft();key,sample,error=future.result();i+=1
            if sample:data[key]=extracted[key]=sample
            else:skipped.append(error)
            if i%250==0:persist()
            tick(i,len(tasks),'Extracting geometry features · '+item[0].name,i==len(tasks));fill()
    persist()
    if progress:progress(0,0,'Fitting '+c['model_type'])
    m=fit(data,c['model_type']);m.update(legacy_hash=fingerprint,tools=c['tools'],use_intensity=c['use_intensity'],direction=doc['settings']['mode'],trained_at=datetime.now(timezone.utc).isoformat());return m,skipped


def calibration_folders(ok,ng,doc,progress=None):
    """Independent calibration; both exact source and known cell overlap are forbidden."""
    import compact_inspection as compact
    import recipe
    from locate import image_files,parse_filename
    from sklearn.linear_model import LogisticRegression
    state=doc.get('phase2');model=(state or {}).get('model')
    if not model or model.get('legacy_hash')!=recipe.digest(doc['model']) or model.get('direction')!=doc['settings']['mode']:raise ValueError('Train the advanced model first.')
    training={**doc['model']['samples'],**model['samples']}
    def cell(p):
        try:return parse_filename(p)['cell_id'].upper()
        except ValueError:return ''
    train_cells={cell(v['filename']) for v in training.values()}-{''}; seen={}; data=[];samples={}; cells={}
    files=[(p,y) for d,y in ((ok,0),(ng,1)) for p in image_files(d)]
    for i,(p,y) in enumerate(files):
        if progress:progress(i,len(files),'Calibration · '+p.name)
        key=hashlib.sha256(p.read_bytes()).hexdigest();cid=cell(p)
        if not cid or key in training or cid in train_cells:raise ValueError('Calibration overlap or unknown Cell ID: '+p.name)
        if key in seen:
            if seen[key]!=y:raise ValueError('Conflicting calibration label: '+p.name)
            continue
        seen[key]=y
        r,g=compact.inspect_file(p,None,doc['settings']['mode'],doc['model'],make_state({**state['settings'],'mode':'shadow'}))
        if r.get('source_sha256')!=key:raise ValueError('Source changed during calibration: '+p.name)
        if r.get('status')!='LOCALIZED' or not r.get('advanced_details'):continue
        d=json.loads(r['advanced_details'])
        if d['support']<state['settings']['min_support']:continue
        val=float(np.clip(raw_model_score(model,d['features']),1e-6,1-1e-6));data.append((math.log(val/(1-val)),y));samples[key]={'filename':p.name,'y':y};cells.setdefault(y,set()).add(cid)
    if min(len(cells.get(y,set())) for y in (0,1))<20:raise ValueError('Need at least 20 independent Cell IDs per class after exclusions for experimental calibration; more strongly recommended.')
    x,y=np.array(data).T; fit=LogisticRegression(random_state=42).fit(x[:,None],y.astype(int));slope=float(fit.coef_[0,0]);bias=float(fit.intercept_[0])
    if slope<=0:raise ValueError('Calibration is non-monotonic; model needs improvement, not calibration.')
    return {'slope':slope,'bias':bias,'samples':samples,'method':'independent sigmoid','note':'Sample prevalence affects calibration; not calibrated for production unless representative.'}


def refit_cached(doc,progress=None):
    import recipe
    from datetime import datetime, timezone
    c=settings(doc); old=doc.get('phase2',{}).get('model')
    if not old or old.get('legacy_hash')!=recipe.digest(doc['model']) or old.get('tools')!=c['tools'] or old.get('use_intensity')!=c['use_intensity'] or old.get('direction')!=doc['settings']['mode']:
        raise ValueError('No compatible cached training features. Run folder training.')
    if progress:progress(0,0,'Fitting '+c['model_type']+' from cached training features')
    m=fit(old['samples'],c['model_type']);m.update({k:old[k] for k in ('legacy_hash','tools','use_intensity','direction')});m['trained_at']=datetime.now(timezone.utc).isoformat()
    return m,[]
