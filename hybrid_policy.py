"""Experimental monotone ML/DL routing. Never authorizes production release."""
import math
OK,REVIEW,HIGH='OK Candidate','Need Review','High NG Candidate'
MODES=('ML Only','DL Only','Hybrid Full','Hybrid Review','Hybrid Selective','Hybrid Safety')
def route(mode,category,score,lower,upper):
    if mode not in MODES or not 0<=lower<upper<=1:raise ValueError('Invalid routing configuration')
    if mode=='ML Only':return False
    if mode in ('DL Only','Hybrid Full'):return True
    if mode=='Hybrid Review':return category==REVIEW
    if mode=='Hybrid Safety':return category==OK
    return category==REVIEW or (category==OK and score is not None and lower<=score<upper)
def decide(mode,ml,routed,dl,threshold,error=False):
    if ml not in (OK,REVIEW,HIGH):raise ValueError('Unknown ML category')
    if not routed:return ml,'Not routed'
    if error or dl is None or not math.isfinite(dl):return (HIGH if ml==HIGH else REVIEW),'DL unavailable; review required'
    flag=dl>=threshold
    if mode=='DL Only':return (REVIEW if flag else OK),'DL-only comparison; not release'
    if ml==HIGH:return HIGH,'Preserve ML high NG'
    if ml==REVIEW:return REVIEW,'Preserve ML review; DL agreement' if flag else 'ML/DL disagreement; preserve review'
    return (REVIEW if flag else OK),'DL additional flag' if flag else 'Both below screening thresholds'
