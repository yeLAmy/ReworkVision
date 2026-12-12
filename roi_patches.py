"""Experimental native-resolution ROI tiles; no changes to ML classification."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import cv2
import numpy as np
import roi_config
from locate import parse_filename, locate_with_method

@dataclass(frozen=True)
class Patch:
    group: str
    orientation: str
    cell_id: str
    source_hash: str
    x: int
    y: int
    width: int
    height: int
    image: np.ndarray
    mask: np.ndarray

def starts(lo,hi,tile,step):
    if hi-lo<=tile:return [lo]
    return sorted(set(list(range(lo,hi-tile+1,step))+[hi-tile]))

def extract(path,config,mode='filename',tile=256,overlap=64):
    """Yield bounded, unresized grayscale patches and valid-pixel masks.
    Patches never infer labels from filenames. Caller assigns dataset split/label.
    Edge tiles may be smaller than tile; coordinates refer to original image.
    """
    if not 64<=tile<=1024 or not 0<=overlap<tile:raise ValueError('Invalid patch dimensions')
    gray,digest=load_source(path)
    yield from extract_loaded(path,gray,digest,config,mode,tile,overlap)

def load_source(path):
    path=Path(path)
    if path.stat().st_size>64*1024**2:raise ValueError('Source file exceeds 64 MB preview limit')
    with path.open('rb') as f:raw=f.read(64*1024**2+1)
    if len(raw)>64*1024**2:raise ValueError('Source file exceeds 64 MB preview limit')
    gray=cv2.imdecode(np.frombuffer(raw,np.uint8),0)
    if gray is None:raise ValueError('Unreadable image')
    if gray.size>24_000_000:raise ValueError('Source exceeds 24 megapixel preview limit')
    return gray,hashlib.sha256(raw).hexdigest()

def extract_loaded(path,gray,digest,config,mode='filename',tile=256,overlap=64,progress=None,cancel=None,settings=None,coverage=None):
    if not 64<=tile<=1024 or not 0<=overlap<tile:raise ValueError('Invalid patch dimensions')
    if settings is not None:mode=settings.orientation
    meta=parse_filename(Path(path));forced=meta['filename_orientation'] if mode=='filename' else mode.upper() if mode in ('top','bottom') else None
    if progress:progress('Locating cell / ROI')
    orientation,_,rois,_,_=locate_with_method(gray,forced)
    h,w=gray.shape
    for group,names in roi_config.groups(config).items():
        if settings is not None and group not in settings.groups:continue
        if cancel and cancel():return
        if progress:progress(f'Extracting {group} ROI')
        polys=[rois[n].astype(np.int32) for n in names];mask=np.zeros((h,w),np.uint8)
        cv2.fillPoly(mask,polys,255)
        x,y,bw,bh=cv2.boundingRect(np.vstack(polys));x=max(0,x);y=max(0,y);ex=min(w,x+bw);ey=min(h,y+bh)
        if ex<=x or ey<=y:
            if coverage is not None:coverage[group]=(int(np.count_nonzero(mask)),0,0)
            continue
        t,o=settings.dimensions(group) if settings is not None else (tile,overlap)
        ys=starts(y,ey,t,t-o);xs=starts(x,ex,t,t-o)
        covered=np.zeros((ey-y,ex-x),np.uint8) if coverage is not None else None
        count=0
        if len(ys)*len(xs)>8192:raise ValueError('Too many candidate tiles. Reduce overlap or increase tile size.')
        for yy in ys:
            for xx in xs:
                if cancel and cancel():return
                m=mask[yy:min(ey,yy+t),xx:min(ex,xx+t)]
                if not m.any():continue
                if settings is not None and np.count_nonzero(m)*100 < settings.min_fill*m.size:continue
                count+=1
                if covered is not None:covered[yy-y:yy-y+m.shape[0],xx-x:xx-x+m.shape[1]] |= m
                im=gray[yy:yy+m.shape[0],xx:xx+m.shape[1]].copy()
                yield Patch(group,orientation,meta['cell_id'],digest,xx,yy,im.shape[1],im.shape[0],im,m.copy())
        if coverage is not None:coverage[group]=(int(np.count_nonzero(mask)),int(np.count_nonzero(covered)),count)
