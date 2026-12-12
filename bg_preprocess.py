"""Phase 2.14.3 experimental preprocessing. Original image geometry and ROI masks stay unchanged."""
import numpy as np
from locate import locate_with_method
PRESETS={'BG-00':('none','replicate'),'BG-01':('contrast','replicate'),'BG-02':('mask','replicate'),'BG-03':('protected','replicate'),'BG-04':('none','reflect'),'BG-05':('none','replicate'),'BG-06':('protected','reflect')}
def config(preset='BG-03',margin=32,padding=None):
    if preset not in PRESETS:raise ValueError('Unknown background experiment')
    mode,pad=PRESETS[preset];margin=int(margin)
    if not 0<=margin<=256:raise ValueError('Protection margin must be 0–256 px')
    if padding is not None:
        if preset!='BG-06' or padding not in ('reflect','replicate'):raise ValueError('Padding override only available for BG-06')
        pad=padding
    return dict(preset=preset,mode=mode,padding=pad,margin=margin if mode=='protected' else 0,feather=16 if mode=='protected' else 0,neutral=128,contrast=.25)
def validate(c):
    expected=config(c['preset'],c['margin'],c['padding'] if c['preset']=='BG-06' else None)
    if c!=expected:raise ValueError('Invalid preprocessing metadata')
    return expected

def signed_distance(shape,orientation,end,rois):
    h,w=shape;y=np.arange(h,dtype=np.float32)[:,None];x=np.arange(w,dtype=np.float32)[None,:]
    def center(poly):
        a=(poly[0]+poly[1])/2.;b=(poly[2]+poly[3])/2.
        return a[0]+(b[0]-a[0])*(y-a[1])/max(1.,b[1]-a[1])
    return np.minimum(np.minimum(x-center(rois['left']),center(rois['right'])-x),y-end if orientation=='TOP' else end-y)
def transform(gray,orientation,c):
    c=validate(c)
    if c['mode']=='none':return gray.copy(),np.zeros(gray.shape,np.uint8)
    ori,end,rois,_,_=locate_with_method(gray,orientation)
    d=signed_distance(gray.shape,ori,end,rois)
    if c['mode']=='protected':alpha=np.clip((-d-c['margin'])/c['feather'],0,1)
    else:alpha=(d<0).astype(np.float32)
    if c['mode']=='contrast':alpha*=1-c['contrast']
    out=np.rint(gray.astype(np.float32)*(1-alpha)+c['neutral']*alpha).clip(0,255).astype(np.uint8)
    return out,np.rint(alpha*255).astype(np.uint8)
def pad_indices(n,target,mode):
    if n<1 or target<n or mode not in ('reflect','replicate'):raise ValueError('Invalid padding shape/mode')
    a=np.arange(target,dtype=np.int64)
    if mode=='replicate' or n==1:return np.minimum(a,n-1)
    period=2*(n-1);a=a%period;return np.minimum(a,period-a)
