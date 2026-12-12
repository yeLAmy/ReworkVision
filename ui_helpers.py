"""Presentation-only helpers. No changes to inspection or scoring algorithms."""
import json, math
from classification import CATEGORIES
import compact_inspection as compact

HEADERS=['Cell ID','View','Status','Legacy LR Score','Label','Override','Captured at','Category','Combined Risk Score','Decision Score','Edge Score','Blob Score','Curvature Score','Advanced Model Score','ROI Support','Primary Detection','Filename']
SCORE_COLUMNS=(3,8,9,10,11,12,13,14)
ORDER=(0,1,7,9,13,4,2,10,11,12,15,3,8,14,5,6,16)
HIDDEN=(3,5,6,8,10,11,12,14,15,16)
WIDTHS=(110,70,130,125,65,75,160,145,150,115,90,90,110,175,100,145,250)
TIPS={3:'Legacy logistic regression (24 intensity/blackhat features). Diagnostic only in Advanced Only.',8:'Experimental combined risk; not necessarily used for the actual decision.',9:'Score used by the inspection mode recorded for this row. Category also depends on rules and inspection quality.',10:'Edge deviation response.',11:'Dark blob response.',12:'Edge curvature response.',13:'Advanced feature model score; actual algorithm is recorded per image. Blank if unavailable.',14:'Boundary support, not calibrated ROI confidence.',15:'Strongest available response across executed tools, including shadow results; not a verified defect type. See score details for actual decision reason.'}
MODEL_SCORE_NAMES={'lr':'Advanced LR Score','rf':'Random Forest Score','xgb':'XGBoost Score'}
def advanced_score_name(kind):
    return MODEL_SCORE_NAMES.get(kind,'Advanced Model Score')
def saved_advanced_kind(row):
    try:
        a=json.loads(row.get('advanced_details') or '{}')
        return a.get('ml_type') if isinstance(a,dict) else None
    except (ValueError,TypeError):return None

def advanced_header(active_kind, run_kind=None, has_results=False, mixed=False):
    # Never relabel historical scores with the currently selected model.
    return advanced_score_name(None if mixed else run_kind if has_results else active_kind)

def response_label(value, row):
    if value=='ML':return 'Legacy LR'
    if value=='Advanced ML':return advanced_score_name(saved_advanced_kind(row)).removesuffix(' Score')
    return value

def number(v):
    try:
        v=float(v)
        return v if math.isfinite(v) and 0<=v<=1 else None
    except (TypeError,ValueError):return None

def scores(row):
    ml=number(row.get('model_score')); combined=number(row.get('hybrid_score')); hybrid=row.get('decision_mode')=='hybrid'
    try:d=json.loads(row.get('advanced_details') or '{}')
    except (ValueError,TypeError):d={}
    enabled=d.get('settings',{}).get('tools',[])
    vals=[number(d.get('tools',{}).get(k)) if k in enabled else None for k in ('edge','blob','curvature')]
    adv=number(d.get('ml_score')); support=number(d.get('support'))
    candidates=[('ML',ml)]
    candidates.extend(zip(('Edge Deviation','Dark Blob','Edge Curvature','Advanced ML'),[*vals,adv]))
    available=[(k,v) for k,v in candidates if v is not None]
    primary=max(available,key=lambda x:x[1])[0] if available else '—'
    if row.get('error') or row.get('warning') or row.get('status')!='LOCALIZED' or not row.get('geometry_valid'):primary='Inspection review'
    elif hybrid and (combined is None or row.get('advanced_error') or row.get('hybrid_reason')=='Inspection support insufficient'):primary='Inspection review'
    return {3:ml,8:combined,9:number(row.get('final_score')) if 'final_score' in row else combined if hybrid else ml,10:vals[0],11:vals[1],12:vals[2],13:adv,14:support,15:primary}

def linked(low,high,which,value):
    # integer ticks, one tick minimum separation
    v=int(value)
    if which=='low':
        low=max(0,min(9999,v)); high=max(high,low+1)
    else:
        high=max(1,min(10000,v)); low=min(low,high-1)
    return low,high

def preview(rows,low,high):
    counts=dict.fromkeys(CATEGORIES,0)
    for row in rows:
        cat,_=compact.classify(row,None,low,high)
        counts[cat]+=1
    return counts

def cell_matches(cell_id, query):
    return str(query).strip().casefold() in str(cell_id).casefold()

def analysis_snapshot(row):
    """Display saved decision evidence, never recompute with current settings."""
    try: a=json.loads(row.get('advanced_details') or '{}')
    except (ValueError,TypeError): a={}
    v=scores(row); mode=row.get('decision_mode') or 'legacy'; reason=row.get('classification_reason') or 'Not recorded'
    low=number(row.get('ok_threshold')); high=number(row.get('high_ng_threshold'))
    settings=a.get('settings',{}); rule=number(a.get('rule_score')); rh=number(settings.get('rule_high')); adv=v[13]
    trace=[f'ROI: {row.get("status") or "Unknown"} · geometry valid: {bool(row.get("geometry_valid"))}',f'Inspection mode: {mode}']
    if row.get('error') or row.get('warning'):trace.append(str(row.get('error') or row.get('warning')))
    if mode=='shadow':trace.append('Shadow measurements are diagnostic only; actual classification uses Legacy LR.')
    if mode=='hybrid':
        trace.append('Combined risk = maximum of available Legacy LR, local rule risk and advanced model score; the category also depends on decision gates.')
        if reason=='Experimental local/ML rule':
            if rule is not None and rh is not None and rule>=rh:trace.append(f'Local rule triggered: {rule:.4f} ≥ {rh:.4f}')
            adv_high=settings.get('model_thresholds',{}).get(settings.get('model_type'),[low,high])[1]
            if adv is not None and adv_high is not None and adv>=adv_high:trace.append(f'Advanced ML triggered: {adv:.4f} ≥ {adv_high:.4f}')
        if reason=='Experimental review':
            if rule is not None and rh is not None:trace.append(f'Local rule risk {rule:.4f}; local high limit {rh:.4f} (separate from ML threshold).')
            if adv is None:trace.append('Advanced ML score unavailable.')
            if v[9] is not None and low is not None:trace.append(f'Combined risk {v[9]:.4f}; global review limit {low:.4f}; custom model limits may differ.')
        if reason=='Legacy high NG':trace.append('Legacy LR high-NG decision is preserved.')
        if reason=='Inspection support insufficient':trace.append('Quality gate requires review, regardless of the numerical score.')
    elif reason=='Score threshold' and v[3] is not None and low is not None and high is not None:
        score=v[3]; trace.append(f'{score:.4f} < {low:.4f}' if score<low else f'{score:.4f} ≥ {high:.4f}' if score>=high else f'{low:.4f} ≤ {score:.4f} < {high:.4f}')
    if mode in ('advanced_only','ensemble'):trace.append('Advanced ML thresholds: '+str(settings.get('model_thresholds',{}).get(settings.get('model_type'),[low,high]))+'; ROI quality gate applies. Ensemble uses the more conservative of the two ML categories, not a probability average.')
    trace.append('Recorded decision: '+reason+' → '+str(row.get('category') or 'Unclassified'))
    return dict(scores=v, advanced=a, mode=mode, reason=reason, low=low, high=high, trace=trace)
