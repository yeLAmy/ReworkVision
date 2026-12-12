"""Presentation-only description of effective thresholds; no inference changes."""
NAMES={'lr':'Logistic Regression','rf':'Random Forest','xgb':'XGBoost'}
MODES={'legacy':'Legacy LR','shadow':'Shadow','advanced_only':'Advanced Only','ensemble':'Ensemble','hybrid':'Hybrid'}
def threshold_view(c,low,high,ready=True):
    mode=c.get('mode','shadow'); kind=c.get('model_type','rf'); custom=c.get('model_thresholds',{}); uses=mode in ('advanced_only','ensemble','hybrid'); override=uses and kind in custom
    a,b=custom[kind] if override else (low,high)
    label=NAMES.get(kind,kind) if uses else 'Legacy LR'
    detail=f'Global defaults: {low:.4f} / {high:.4f}'
    if mode=='shadow':detail+=' · Advanced model is diagnostic only'
    if mode in ('ensemble','hybrid'):detail+=' · Legacy LR also applies'+(' · Geometry rules apply' if mode=='hybrid' else '')
    if uses and not ready:detail+=' · Selected model unavailable; review safeguards apply'
    return dict(low=a,high=b,label=label,source='Custom' if override else 'Global',detail=detail,custom=override,uses=uses,kind=kind)
