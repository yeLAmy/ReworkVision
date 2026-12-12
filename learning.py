"""Experimental image-level classifier. Human labels only; never production release."""
import json, hashlib, math
from pathlib import Path
import numpy as np
import cv2
from locate import locate, build_suspicion, parse_filename

MODEL_PATH = Path.home()/'.rework_vision'/'model_v1.json'

def features(gray, rois, heat):
    result=[]
    for name in ('left','right','end_left','end_right','corner_left','corner_right'):
        mask=np.zeros(gray.shape,np.uint8); cv2.fillPoly(mask,[rois[name].astype(np.int32)],1)
        v=heat[mask>0]
        result.extend([float(np.percentile(v,99)),float(np.percentile(v,99.9)),float(np.mean(v)),float(np.mean(v>.4))])
    return np.array(result,dtype=float)

def load(path=MODEL_PATH):
    if path.exists(): return json.loads(path.read_text())
    seed=Path(__file__).with_name('starter_model.json')
    return json.loads(seed.read_text()) if path==MODEL_PATH and seed.exists() else None

def score(model,x):
    z=np.clip((x-np.array(model['mean']))/np.array(model['std']),-8,8)
    return float(1/(1+np.exp(-np.clip(z@np.array(model['weights'])+model['bias'],-30,30))))

def train(samples, path=MODEL_PATH, progress=None):
    old=load(path); data=dict(old['samples']) if old else {}; skipped=[]
    samples=list(samples)
    for i,(f,label,mode) in enumerate(samples,1):
        if progress:progress(i-1,len(samples),f'Extracting features · {Path(f).name}')
        try:
            f=Path(f); raw=f.read_bytes(); key=hashlib.sha256(raw).hexdigest()
            if label not in ('OK','NG'): raise ValueError('manual label required')
            gray=cv2.imdecode(np.frombuffer(raw,np.uint8),0)
            if gray is None: raise ValueError('unreadable')
            forced=mode.upper() if mode in ('top','bottom') else parse_filename(f)['filename_orientation'] if mode=='filename' else None
            try: _,_,rois=locate(gray,forced)
            except ValueError:
                _,_,rois=locate(gray,forced or parse_filename(f)['filename_orientation'],relaxed=True)
            heat,_=build_suspicion(gray,rois)
            data[key]={'x':features(gray,rois,heat).tolist(),'y':int(label=='NG'),'filename':f.name}
        except Exception as e: skipped.append(f'{Path(f).name}: {e}')
        finally:
            if progress:progress(i,len(samples),'Extracting training features')
    if not data or len({v['y'] for v in data.values()})<2: raise ValueError('Need manually labeled OK and NG samples. '+ '; '.join(skipped[:3]))
    x=np.array([v['x'] for v in data.values()]); y=np.array([v['y'] for v in data.values()]); mean=x.mean(0); std=np.maximum(x.std(0),.005); z=np.clip((x-mean)/std,-8,8)
    # Refit using all retained examples; avoids forgetting earlier data.
    w=np.zeros(z.shape[1]); b=0.; cw=np.where(y==1,.5/max(1,y.sum()),.5/max(1,(1-y).sum()))
    for step in range(500):
        if progress and step%10==0:progress(step,500,'Fitting model · optimization iterations')
        pred=1/(1+np.exp(-np.clip(z@w+b,-30,30))); err=(pred-y)*cw
        w-=.12*(z.T@err+.025*w); b-=.12*err.sum()
    if progress:progress(500,500,'Model fitting complete')
    model=dict(version=(old['version']+1 if old else 1),samples=data,mean=mean.tolist(),std=std.tolist(),weights=w.tolist(),bias=float(b))
    if progress:progress(0,0,'Saving model…')
    path.parent.mkdir(parents=True,exist_ok=True)
    if old: path.with_name(f'model_backup_v{old["version"]}.json').write_text(json.dumps(old),encoding='utf-8')
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(model),encoding='utf-8'); tmp.replace(path)
    return model,skipped
