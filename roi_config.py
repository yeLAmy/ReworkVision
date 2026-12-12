"""Versioned ROI feature selection. Legacy 24-vector layout stays intact.
Excluded coordinates have exactly zero fitted weights. Merged corner masks require
new samples because their side statistics have a different meaning.
"""
from pathlib import Path
from copy import deepcopy
from functools import lru_cache
import hashlib
import cv2
import numpy as np
import learning
from locate import locate, build_suspicion, parse_filename

NAMES=('left','right','end_left','end_right','corner_left','corner_right')
LABELS=('Left Edge','Right Edge','End Left','End Right','Corner Left','Corner Right')
PROFILES=(('All 6 ROIs',NAMES,False),('4 ROIs — exclude corner contributions',NAMES[:4],False),('4 ROIs — merge corners into sides',NAMES[:4],True),('2 ROIs — side edges only',NAMES[:2],False))

@lru_cache(maxsize=1)
def signature():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def config(active=None,merge=False):
    active=list(NAMES if active is None else active)
    if not active or len(set(active))!=len(active) or any(n not in NAMES for n in active):raise ValueError('Select at least one valid ROI.')
    if type(merge) is not bool:raise ValueError('Invalid merge setting')
    if merge and (not {'left','right'}.issubset(active) or any(n.startswith('corner') for n in active)):raise ValueError('Merged corners require both side ROIs and no independent corner ROIs.')
    return dict(active_rois=[n for n in NAMES if n in active],merge_corners=merge,feature_engine=signature())

def settings_config(settings):return config(settings.get('active_rois'),settings.get('merge_corners',False))
def model_config(model):return config((model or {}).get('active_rois'),(model or {}).get('merge_corners',False))
def is_legacy(c):return c['active_rois']==list(NAMES) and not c['merge_corners']
def active_mask(c):return np.repeat([n in c['active_rois'] for n in NAMES],4)
def description(c):return f"{len(c['active_rois'])} ROIs / {4*len(c['active_rois'])} active features"+(' · corners merged' if c['merge_corners'] else '')

def groups(c):
    return {n:([n,'corner_'+n] if c['merge_corners'] and n in ('left','right') else [n]) for n in c['active_rois']}

def feature_vector(gray,rois,heat,c):
    x=learning.features(gray,rois,heat)
    if c['merge_corners']:
        for i,n in enumerate(('left','right')):
            mask=np.zeros(gray.shape,np.uint8)
            for p in (n,'corner_'+n):cv2.fillPoly(mask,[rois[p].astype(np.int32)],1)
            v=heat[mask>0]
            x[i*4:i*4+4]=[np.percentile(v,99),np.percentile(v,99.9),np.mean(v),np.mean(v>.4)]
    return x

def fit(data,c,version=1,progress=None):
    if not data or {v['y'] for v in data.values()}!={0,1}:raise ValueError('Need manually labeled OK and NG samples.')
    x=np.array([v['x'] for v in data.values()],dtype=float); y=np.array([v['y'] for v in data.values()]); mean=x.mean(0); std=np.maximum(x.std(0),.005)
    mask=active_mask(c); z=np.clip((x-mean)/std,-8,8)[:,mask]; w=np.zeros(z.shape[1]); b=0.; cw=np.where(y==1,.5/max(1,y.sum()),.5/max(1,(1-y).sum()))
    for step in range(500):
        if progress and step%10==0:progress(step,500,'Fitting selected ROI features')
        pred=1/(1+np.exp(-np.clip(z@w+b,-30,30))); err=(pred-y)*cw
        w-=.12*(z.T@err+.025*w); b-=.12*err.sum()
    weights=np.zeros(24); weights[mask]=w
    if progress:progress(500,500,'Model fitting complete')
    return dict(version=version,samples=deepcopy(data),mean=mean.tolist(),std=std.tolist(),weights=weights.tolist(),bias=float(b),**c)

def refit(model,c,progress=None):
    if model_config(model)['merge_corners']!=c['merge_corners']:raise ValueError('ROI geometry changed. Train from original images instead.')
    return fit(model['samples'],c,model['version']+1,progress)

def train(samples,model,c,progress=None):
    if model and model_config(model)!=c:raise ValueError('Model and ROI configuration differ.')
    data=dict(model['samples']) if model else {}; skipped=[]; samples=list(samples)
    for i,(f,label,mode) in enumerate(samples,1):
        if progress:progress(i-1,len(samples),'Extracting ROI features · '+Path(f).name)
        try:
            f=Path(f); raw=f.read_bytes(); key=hashlib.sha256(raw).hexdigest()
            if label not in ('OK','NG'):raise ValueError('Manual label required')
            gray=cv2.imdecode(np.frombuffer(raw,np.uint8),0)
            if gray is None:raise ValueError('Unreadable image')
            forced=mode.upper() if mode in ('top','bottom') else parse_filename(f)['filename_orientation'] if mode=='filename' else None
            orient,_,rois=locate(gray,forced,relaxed=True)
            heat,_=build_suspicion(gray,rois)
            data[key]={'x':feature_vector(gray,rois,heat,c).tolist(),'y':int(label=='NG'),'filename':f.name}
        except Exception as e:skipped.append(f'{Path(f).name}: {e}')
        finally:
            if progress:progress(i,len(samples),'Extracting ROI features')
    return fit(data,c,model['version']+1 if model else 1,progress),skipped
