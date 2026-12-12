"""Presentation preferences and bounded resource monitoring. No model changes."""
import shutil
from pathlib import Path
from collections import OrderedDict
PROFILES={
 'Resource Saving':dict(refresh=1000,log=1000,cache=128,monitor=10000,workers=2),
 'Balanced':dict(refresh=500,log=2000,cache=256,monitor=5000,workers=4),
 'High Performance':dict(refresh=250,log=5000,cache=512,monitor=5000,workers=4),
}
PRESETS={'Inspection':(0,1,7,9,13,2),'Review':(0,1,7,9,13,4,2,15),'Development':(0,1,9,3,10,11,12,13,8,14,7,4,15,2,5,6,16)}
class ByteCache:
    def __init__(self,limit):self.limit=limit;self.used=0;self.items=OrderedDict()
    def resize(self,limit):self.limit=limit;self.trim()
    def trim(self):
        while self.used>self.limit and self.items:
            _,(_,size)=self.items.popitem(last=False);self.used-=size
    def clear(self):self.items.clear();self.used=0
    def get(self,key):
        if key not in self.items:return None
        self.items.move_to_end(key);return self.items[key][0]
    def put(self,key,value,size):
        if key in self.items:self.used-=self.items.pop(key)[1]
        if size<=self.limit:self.items[key]=(value,size);self.used+=size
        self.trim()

def disk_free(path):
    p=Path(path or Path.home())
    while not p.exists() and p!=p.parent:p=p.parent
    return shutil.disk_usage(p)

def decision_config(settings,phase):
    """Exclude runtime worker count, keep model selection / rules / thresholds."""
    s=dict(settings);p=dict(phase or {});p.pop('workers',None);return s,p

RANGES={'refresh':(250,2000),'log':(250,5000),'cache':(32,512),'monitor':(5000,30000),'workers':(1,4)}
def profile_config(name,overrides=None):
    base=dict(PROFILES.get(name,PROFILES['Balanced']));overrides=overrides or {}
    for key,(low,high) in RANGES.items():
        try:value=int(overrides.get(key,base[key]))
        except (ValueError,TypeError):value=base[key]
        base[key]=max(low,min(high,value))
    return base

def cap_snapshot(doc,cap):
    """Shallow copy only changed dictionaries; source recipe is never modified."""
    if not doc or not doc.get('phase2'):return doc
    state=doc['phase2'];cfg=state['settings'];workers=min(int(cfg['workers']),max(1,min(4,int(cap))))
    if workers==cfg['workers']:return doc
    return {**doc,'phase2':{**state,'settings':{**cfg,'workers':workers}}}

def matching_validation_snapshot(doc,signature,expected):
    """Only runtime worker-count variation may be reconciled, with exact signature verification."""
    if signature(doc)==expected:return doc
    if doc and doc.get('phase2'):
        for cap in range(1,int(doc['phase2']['settings']['workers'])):
            candidate=cap_snapshot(doc,cap)
            if signature(candidate)==expected:return candidate
    raise ValueError('Load the original matching Recipe and settings before resuming.')
