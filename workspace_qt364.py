"""Qt workstation bindings. Never copy OS-specific paths or runtime selection."""
from pathlib import Path
from PySide6.QtCore import QSettings
import workspace364 as ws
from comparison_checkpoint import atomic,read

PATHS={'recipe':'01_Recipes','reports':'05_Validation','results':'06_Inspection/Inspection_Results','exports':'06_Inspection/Hybrid_Shadow','recovery':'05_Validation/Recovery','labels':'06_Inspection/Manual_Review'}
EXPORT_DEFAULTS={'export_merge363':False,'export_split361':True,'export_original361':True,'export_overlay361':False,'export_fmt361':0,'export_cat361_OK Candidate':False,'export_cat361_Need Review':True,'export_cat361_High NG Candidate':True}
def path_default(key):
    w=ws.active()
    if not w:return None
    if key in PATHS:return ws.output(PATHS[key],'')
    if key.startswith(('training_','validation_','testing_')):
        root=ws.dataset_root(w)
        if root:
            s,l=key.split('_');found=[p for a,b,o,p in ws.split_roots(root) if a==s and b==l.upper()]
            if len(found)==1:return str(found[0])
            return '' # legacy flat-six folder dialog must not silently choose one direction
    return None

def store_for(key):
    w=ws.active();return QSettings('ReworkVision','WorkspacePaths_'+ws.workspace_id(w)) if w else QSettings('ReworkVision','DefaultPaths')
def apply_preferences(window):
    w=ws.active()
    if not w:return
    p=w/'08_Settings'/'export_preferences.json'
    if p.is_file():
        d=read(p)
        for k,default in EXPORT_DEFAULTS.items():
            v=d.get(k,default)
            if type(v)==type(default):window.settings.setValue(k,v)
    else:save_preferences(window)
def save_preferences(window):
    w=ws.active()
    if w:atomic(w/'08_Settings'/'export_preferences.json',{k:window.settings.value(k,v,type=type(v)) for k,v in EXPORT_DEFAULTS.items()})

def resource_scan(w,progress=lambda s:None):
    import resource_center3642 as rc
    d=QSettings('ReworkVision','DLRuntime');s=QSettings('ReworkVision','Safety363');c=QSettings('ReworkVision','Comparison34');f=QSettings('ReworkVision','Feedback361');old=QSettings('ReworkVision','DefaultPaths')
    saved={'repro_manifest':[s.value('manifest',''),c.value('manifest','')],'manifest':[d.value('last_completed_manifest',''),f.value('manifest',''),c.value('manifest','')], 'queue':[s.value('queue',''),c.value('queue',''),d.value('orientation_queue','')], 'comparison':[], 'weights':[d.value('weights',''),s.value('weights',''),c.value('weights','')], 'teacher_small':[c.value('small','')], 'teacher_medium':[c.value('medium','')], 'bg03':[d.value('bg_model','')], 'efficientad':[d.value('ea_model','')]}
    return rc.scan(w,saved,[old.value('exports','')],python=d.value('python',''),progress=progress)

def import_saved(window,w,progress=lambda s:None):
    """Explicitly migrate previously configured approved files, not OS settings."""
    from comparison_checkpoint import read
    import default_recipe,resource_center3642 as rc
    report=resource_scan(w,progress);applied=rc.consolidate(w,report,progress)
    out=[role+': '+str(item.get('path') or item.get('issue') or item['status']) for role,item in applied.items()]
    out.extend(role+': '+row['status']+' — '+row['recommendation'] for role,row in report.items() if row['status'] not in ('Available','Verified'))
    # Preserve explicit previous custom default. Copy only immutable recipe snapshot and register.
    legacy=ws.local_dir()/'default_recipes'/'index.json'
    if legacy.is_file() and not default_recipe.state().get('active'):
        try:
            d=read(legacy);k=d.get('active')
            if k:
                if not isinstance(k,str) or len(k)!=64 or any(x not in '0123456789abcdef' for x in k):raise ValueError('Invalid old default ID')
                p=legacy.parent/(k+'.vision');from comparison_checkpoint import digest
                if digest(p)!=k:raise ValueError('Old default hash mismatch')
                if d.get('autoload',True):default_recipe.register(p)
                out.append('Previous custom default migrated')
        except Exception as e:out.append('Default recipe: '+str(e))
    return out

def update_resource_settings(w):
    """Existing dialogs also consult these local settings; portable bindings take precedence."""
    d=QSettings('ReworkVision','DLRuntime');s=QSettings('ReworkVision','Safety363');c=QSettings('ReworkVision','Comparison34');f=QSettings('ReworkVision','Feedback361')
    for role,targets in {'manifest':[(d,'last_completed_manifest'),(c,'manifest'),(f,'manifest')],'repro_manifest':[(s,'manifest')],'queue':[(s,'queue'),(c,'queue'),(d,'orientation_queue')],'weights':[(d,'weights'),(s,'weights'),(c,'weights')],'teacher_small':[(c,'small')],'teacher_medium':[(c,'medium')],'bg03':[(d,'bg_model')],'efficientad':[(d,'ea_model')]}.items():
        p=ws.discover(w,role)
        if p:
            for settings,k in targets:settings.setValue(k,str(p))
    root=ws.dataset_root(w)
    if root:f.setValue('root',str(root))
    for settings in (d,s,c,f):settings.sync()
