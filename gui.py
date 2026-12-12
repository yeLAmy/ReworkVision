"""PySide6 workstation for offline Rework Vision. Existing engine unchanged."""
from language_ui import tr
import sys, csv, math, hashlib, json, time, shutil
from tempfile import mkdtemp
from pathlib import Path
from PySide6.QtCore import Qt, QThread, Signal, QSettings, QItemSelectionModel, QItemSelection, QTimer, QSignalBlocker, Slot
from PySide6.QtGui import QPixmapCache, QPixmap, QColor, QAction, QImageReader, QKeySequence, QPainter, QPen, QImage, QIcon
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QToolButton, QComboBox, QSplitter, QGraphicsView, QGraphicsScene,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QPlainTextEdit,
    QFileDialog, QMessageBox, QProgressBar, QMenu, QCheckBox, QFrame, QSizePolicy, QDoubleSpinBox, QSpinBox, QDialog, QDialogButtonBox, QFormLayout, QSlider, QStyle, QLineEdit, QTabWidget, QScrollArea, QWidgetAction)
from locate import image_files, parse_filename, MODES
import compact_inspection as compact
import learning
import recipe
import roi_config as roi
import batch_training
import validation
from path_settings import Paths, nearest
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
import validation_recovery as vrecovery
import advanced, run_checkpoint
import inspection_timing as timing
import ui_helpers as ui
import dashboard as dash
import ui_polish as polish
import theme_manager as theme
import patch_preview
import patch_dataset_ui
import patch_verify_ui
import dl_runtime_ui
import dataset_loading_ui
import dl_jobs_ui
import knowledge_ui
import hardware_ui
import default_recipe
import workspace364 as ws
import workspace_qt364 as wqt
import workspace_ui364
import resource_ui as resources
from queue_model import QueueTable
from preview_ui import PreviewWorker
from copy import deepcopy
from classification import CATEGORIES, EXTRA_FIELDS, validate, new_export, export_one, write_manifest

STYLE='''
QWidget { background:#202a35; color:#dce1e8; font-family:Segoe UI; font-size:12px; }
QMainWindow, QMenuBar {background:#151a21;}
QFrame#panel {background:#252b33; border:1px solid #343c47; border-radius:6px;}
QLabel#heading {font-size:19px; font-weight:700; color:#e7edf5;}
QLabel#panelHeading {font-size:14px; font-weight:700; color:#b9ddf5; background:#263b4d; border-radius:4px; padding:7px;}
QLabel#imageHeading {font-size:14px; font-weight:600; color:#e7edf5;}
QLabel#summary {font-weight:600; color:#d5e4f0; padding:4px; background:#263341; border-radius:4px;}
QLineEdit {background:#111820; border:1px solid #41576a; border-radius:5px; padding:7px; selection-background-color:#385872;}
QLineEdit:focus {border:1px solid #75b6e1;}
QTabWidget::pane {border:1px solid #41576a;}
QTabBar::tab {background:#28333f; padding:9px 16px;}
QTabBar::tab:selected {background:#32618b; font-weight:600;}
QMenu::item {padding:6px 24px 6px 8px;}
QMenu::separator {height:1px; background:#41505e; margin:4px 8px;}
QLabel#muted {color:#a0aab8;}
QPushButton,QToolButton,QComboBox {background:#303843; border:1px solid #414b58; border-radius:5px; padding:6px 9px;}
QPushButton:hover,QToolButton:hover,QComboBox:hover {background:#414c5a;}
QPushButton:disabled,QToolButton:disabled,QComboBox:disabled {color:#68717d;}
QPushButton#primary {background:#315b83; border-color:#487da6; font-weight:600;}
QPushButton#primary:hover {background:#4076a4;}
QPushButton#primary:disabled {background:#28313b; border-color:#39424e; color:#68717d;}
QPushButton#markOK:enabled {background:#244b3d; color:#a7e6c9;}
QPushButton#markNG:enabled {background:#542e35; color:#ffd0d7;}
QPushButton#markOK:hover:enabled {background:#32674f;}
QPushButton#markNG:hover:enabled {background:#743e46;}
QPushButton:checked {background:#31536b;}
QGraphicsView {background:#11151a; border:1px solid #39424e; border-radius:3px;}
QTableWidget,QTableView,QPlainTextEdit,QTextEdit {background:#181d24; alternate-background-color:#222932; border:1px solid #39424e; selection-background-color:#385872; gridline-color:#303844;}
QHeaderView::section {background:#303843; color:#c6d0db; border:0; padding:7px; font-weight:600;}
QSplitter::handle {background:#3b4653;}
QSplitter::handle:hover {background:#7098b6;}
QProgressBar {background:#151b22; border:0; border-radius:3px; text-align:center; min-height:8px;}
QProgressBar::chunk {background:#568fae; border-radius:3px;}
QMenu {background:#29313a; border:1px solid #475463; padding:4px;}
QMenu::item:selected {background:#385872;}
QLabel#menuGroupHeader, QLabel#menuGroupHeader:disabled {background:transparent; color:#b9ddf5; font-size:11px; font-weight:700; padding:7px 8px 4px 8px;}
QStatusBar {background:#181c22; color:#aab5c2;}
'''


def add_menu_group(menu, title, *, separate=True):
    """Shared noninteractive left-aligned heading for every grouped QMenu.

    Use this instead of a disabled text QAction or QMenu.addSection so
    headings do not reserve the icon column used by ordinary actions.
    """
    if separate and menu.actions():
        menu.addSeparator()
    label = QLabel(title)
    label.setObjectName('menuGroupHeader')
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
    action = QWidgetAction(menu)
    action.setProperty('menuGroupHeader', True)
    action.setText(title)
    action.setDefaultWidget(label)
    action.setEnabled(False)
    menu.addAction(action)
    return action


def menu_icons(menu):
    mapping=[('zoom in','SP_ArrowUp'),('zoom out','SP_ArrowDown'),('fit','SP_DesktopIcon'),('actual','SP_FileDialogDetailedView'),('focus','SP_TitleBarMaxButton'),('reset','SP_BrowserReload'),('show roi','SP_FileDialogDetailedView'),('heat map','SP_MessageBoxWarning'),('defect boxes','SP_DialogApplyButton'),('inspect selected','SP_DialogApplyButton'),('inspect all','SP_FileDialogListView'),('resume','SP_MediaPlay'),('train','SP_ComputerIcon'),('batch','SP_DirIcon'),('export','SP_DialogSaveButton'),('open','SP_DialogOpenButton'),('mark selected ok','SP_DialogApplyButton'),('mark selected ng','SP_DialogCancelButton'),('clear','SP_DialogResetButton'),('override','SP_ArrowRight'),('import','SP_FileIcon'),('default','SP_DialogResetButton'),('filename','SP_FileIcon'),('auto','SP_BrowserReload'),('top','SP_ArrowUp'),('bottom','SP_ArrowDown')]
    for action in menu.actions():
        if action.isSeparator() or action.property('menuGroupHeader'):continue
        if action.menu():menu_icons(action.menu())
        if not action.icon().isNull():continue
        key=action.text().lower().replace('&','')
        for prefix,icon in mapping:
            if key.startswith(prefix):
                action.setIcon(menu.style().standardIcon(getattr(QStyle.StandardPixmap,icon))); break

def search_icon():
    pm=QPixmap(20,20); pm.fill(Qt.GlobalColor.transparent); p=QPainter(pm); p.setRenderHint(QPainter.RenderHint.Antialiasing); p.setPen(QPen(QColor(theme.color('#9abbd2')),2)); p.drawEllipse(3,3,10,10); p.drawLine(12,12,17,17); p.end(); return QIcon(pm)

def panel_heading(text):
    label=QLabel(text); label.setObjectName('panelHeading'); return label

class ImageView(QGraphicsView):
    zoomChanged=Signal(float)
    def __init__(self):
        super().__init__(); self.setScene(QGraphicsScene(self)); self.pix=None; self.fitted=True; self.loaded_path=None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(90,100)
    def set_file(self,path,message='Not available'):
        key=None
        if path:
            try:st=Path(path).stat();key=(str(path),st.st_size,st.st_mtime_ns)
            except OSError:pass
        if key and key==self.loaded_path and self.pix is not None:return
        self.loaded_path=key; self.pix=None; self.scene().clear(); self.resetTransform(); self.fitted=True
        pm=QPixmap()
        if path and Path(path).is_file():
            reader=QImageReader(str(path)); pm=QPixmap.fromImage(reader.read())
        if pm.isNull():
            item=self.scene().addText(message); item.setDefaultTextColor(QColor('#a0aab8')); self.scene().setSceneRect(item.boundingRect()); self.centerOn(item); self.zoomChanged.emit(0); return
        self.pix=self.scene().addPixmap(pm); self.scene().setSceneRect(self.pix.boundingRect()); self.fit_image()
    def set_image(self,image):
        self.loaded_path=None;self.pix=None;self.scene().clear();self.resetTransform();self.fitted=True
        self.pix=self.scene().addPixmap(QPixmap.fromImage(image));self.scene().setSceneRect(self.pix.boundingRect());self.fit_image()
    def set_array(self,arr):
        self.loaded_path=None; self.pix=None; self.scene().clear(); self.resetTransform(); self.fitted=True
        rgb=arr[:,:,::-1].copy(); h,w=rgb.shape[:2]; image=QImage(rgb.data,w,h,3*w,QImage.Format.Format_RGB888).copy()
        self.pix=self.scene().addPixmap(QPixmap.fromImage(image)); self.scene().setSceneRect(self.pix.boundingRect()); self.fit_image()
    def fit_image(self):
        if self.pix is not None:
            self.fitted=True; self.resetTransform(); self.fitInView(self.pix,Qt.AspectRatioMode.KeepAspectRatio); self.zoomChanged.emit(self.transform().m11())
    def actual(self):
        if self.pix is not None:
            self.fitted=False; self.resetTransform(); self.centerOn(self.pix); self.zoomChanged.emit(1.)
    def zoom(self,factor):
        if self.pix is None:return
        old=self.transform().m11(); new=max(.03,min(12.,old*factor)); self.fitted=False; self.scale(new/old,new/old); self.zoomChanged.emit(new)
    def wheelEvent(self,event):
        if self.pix is not None:
            self.zoom(1.2 if event.angleDelta().y()>0 else 1/1.2); event.accept()
        else: super().wheelEvent(event)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.fitted:self.fit_image()

class Viewer(QWidget):
    focusRequested=Signal(object); fitAllRequested=Signal(); resetLayoutRequested=Signal()
    def __init__(self,title):
        super().__init__(); self.setMinimumWidth(120); l=QVBoxLayout(self); l.setContentsMargins(3,3,3,3); l.setSpacing(5)
        bar=QHBoxLayout(); self.title=QLabel(title); self.title.setObjectName("imageHeading"); bar.addWidget(self.title); bar.addStretch(); self.percent=QLabel('—'); bar.addWidget(self.percent)
        self.view=ImageView(); self.view.zoomChanged.connect(lambda n:self.percent.setText(f'{n*100:.0f}%' if n else '—'))
        menu=QMenu(self.view); self.menu=menu
        local_actions=[]
        for text,fn in [('Zoom in',lambda:self.view.zoom(1.25)),('Zoom out',lambda:self.view.zoom(1/1.25)),('Fit',self.view.fit_image),('Actual pixels (1:1)',self.view.actual),('Focus / restore',lambda:self.focusRequested.emit(self))]: local_actions.append(menu.addAction(text,fn))
        menu.addSeparator(); self.fit_all_action=menu.addAction('Fit all images',self.fitAllRequested.emit); menu.addAction('Reset layout',self.resetLayoutRequested.emit)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        def context(pos):
            for action in local_actions:action.setEnabled(self.view.pix is not None)
            menu_icons(menu); menu.exec(self.view.viewport().mapToGlobal(pos))
        self.view.customContextMenuRequested.connect(context); self.view.setToolTip('Right-click: view options · Wheel: zoom · Drag: pan')
        l.addLayout(bar); l.addWidget(self.view,1)

class ScoreItem(QTableWidgetItem):
    def __lt__(self, other):
        def key(item):
            try:
                n=float(item.data(Qt.ItemDataRole.UserRole+1) if item.data(Qt.ItemDataRole.UserRole+1) is not None else item.text())
                if math.isfinite(n):return (1,n)
            except (ValueError,TypeError):pass
            return (0,0.)
        return key(self)<key(other)

class Worker(QThread):
    training_progress=Signal(int,int,str); began=Signal(int,int,str); progress=Signal(int,int,str,object); chunk=Signal(object); result=Signal(object); failed=Signal(str)
    def __init__(self,job,files=None,output=None,mode='filename',overrides=None,model=None,samples=None,thresholds=(.2,.8),records=None,recipe_snapshot=None,recipe_path=None):
        super().__init__(); self.job=job; self.files=files; self.output=output; self.mode=mode; self.overrides=overrides; self.model=model; self.samples=samples; self.thresholds=thresholds; self.records=records; self.recipe_snapshot=recipe_snapshot; self.recipe_path=recipe_path
    def run(self):
        timer=None
        try:
            workspace=ws.active()
            training_rev=None
            if workspace and self.job in ("advanced_train","batch_train"):
                training_rev=ws.training_revision(workspace,self.samples)
            if self.job in ('inspect','resume','classify'):
                previous=timing.read(self.output) if self.job=='resume' else None
                timer=timing.Timer('inspection' if self.job!='classify' else 'reclassification',previous,self.job=='resume')
                # Running marker prevents an interrupted process from masquerading as a fully timed resume.
                marker=dict(previous or {},schema=1,status='running',timing_complete=False,operation=timer.operation)
                try:timing.write(self.output,marker)
                except OSError as exc:self.timing_warning=str(exc)
            if self.job=='calibrate':
                doc=deepcopy(self.recipe_snapshot);doc['phase2']['model']['calibration']=advanced.calibration_folders(*self.samples,doc,self.training_progress.emit);doc['phase2']=advanced.make_state(advanced.settings(doc),doc['phase2']['model'],doc['phase2']);self.result.emit(recipe.save(self.recipe_path,doc,'Independent advanced score calibration'));return
            if self.job in ('advanced_train','refit'):
                doc=deepcopy(self.recipe_snapshot); m,skipped=advanced.refit_cached(doc,self.training_progress.emit) if self.job=='refit' else advanced.train_folders(*self.samples,doc,self.training_progress.emit,Path(str(self.recipe_path)+'.training-checkpoint.json')); doc['schema']=3;doc['phase2']=advanced.make_state(advanced.settings(doc),m,doc.get('phase2'))
                self.training_progress.emit(0,0,'Saving trained model and recipe…')
                saved=recipe.save(self.recipe_path,doc,'Advanced model training / cached refit')
                if workspace:
                    try:ws.provenance(workspace,self.job,self.recipe_path,extra={'dataset_revision':training_rev,'cached_refit':self.job=='refit'})
                    except Exception as e:self.timing_warning='Workspace provenance: '+str(e)
                if self.job=='advanced_train':
                    try:Path(str(self.recipe_path)+'.training-checkpoint.json').unlink(missing_ok=True)
                    except OSError:pass
                recovery=''
                try:
                    p=Path(self.recipe_path);root=p.parent/(p.stem+'.recovery');root.mkdir(exist_ok=True);dst=root/f'r{saved["revision"]:04d}.vision';shutil.copy2(p,dst);recovery=str(dst)
                except OSError as exc:recovery='Backup failed: '+str(exc)
                self.result.emit((saved,skipped,recovery));return
            if self.job in ('inspect','resume'):
                result=run_checkpoint.run(self.files,self.output,self.recipe_snapshot,self.mode,self.overrides,self.model,self.thresholds,self.chunk.emit,self.isInterruptionRequested,self.job=='resume')
                self.record_timing(timer,'complete' if result is not None else 'cancelled',result[0] if result is not None else None)
                self.result.emit(result);return
            if self.job=='validate':
                self.checkpoint=Path(self.records) if self.records else vrecovery.new_path(getattr(self,'recovery_root',None))
                try:self.result.emit(validation.run(*self.samples,self.output,self.recipe_snapshot,self.training_progress.emit,checkpoint=self.checkpoint,resume=bool(self.records),cancel=self.isInterruptionRequested))
                except Exception as exc:raise RuntimeError(str(exc)+('\nRecovery checkpoint: '+str(self.checkpoint) if self.checkpoint.exists() else '\nInitial scan incomplete; restart validation.')) from exc
                return
            if self.job=='roi_recipe':
                cb=self.training_progress.emit; doc=deepcopy(self.recipe_snapshot)
                if self.model is not None:doc['model']=roi.refit(self.model,roi.settings_config(doc['settings']),cb)
                cb(0,0,'Saving new ROI Recipe…')
                self.result.emit(recipe.save(self.recipe_path,doc,'ROI configuration fork')); return
            if self.job=='batch_train':
                cb=self.training_progress.emit
                new_model,summary=batch_training.run(*self.samples,self.model,self.mode,cb,roi.settings_config(self.recipe_snapshot['settings']))
                doc=None
                if summary['added_ok']+summary['added_ng']:
                    cb(0,0,'Saving Recipe and backup…')
                    doc=deepcopy(self.recipe_snapshot); doc['model']=new_model
                    doc=recipe.save(self.recipe_path,doc,'Batch additional training' if self.model else 'Batch initial training')
                    if workspace:
                        try:ws.provenance(workspace,self.job,self.recipe_path,extra={'dataset_revision':training_rev})
                        except Exception as e:self.timing_warning='Workspace provenance: '+str(e)
                self.result.emit((new_model,summary,doc)); return
            if self.job=='train':
                cb=self.training_progress.emit
                from dataset_feedback361 import audit,stage,commit
                from comparison_checkpoint import lock
                cfg=getattr(self,'feedback_config',None)
                if not cfg:raise ValueError('Dataset feedback configuration required')
                with lock(Path(cfg['root'])/'_feedback.lock'):
                    if workspace:
                        if ws.dataset_root(workspace)!=Path(cfg['root']).resolve():raise ValueError('Select the linked workspace Dataset for feedback')
                        before=ws.rev(ws.assert_holdouts(workspace,cfg['root']))
                    cb(0,0,'Auditing dataset and protected splits…')
                    entries=audit(cfg['root'],self.samples,self.model,cfg['manifest'],progress=cb,doc=self.recipe_snapshot)
                    if not entries:raise ValueError('No audited training samples')
                    if any(getattr(self,'feedback_hashes',{}).get(e['source'])!=e['sha256'] for e in entries):raise ValueError('Manual label source changed or missing hash; review again')
                    folder=stage(cfg['root'],entries)
                    doc=deepcopy(self.recipe_snapshot)
                    if getattr(self,'feedback_advanced',False):
                        if any(e['mode'] not in ('filename','default') for e in entries) or doc['settings']['mode']!='filename':raise ValueError('Advanced feedback requires filename orientation')
                        trained,skipped=advanced.train_folders(folder/'OK' if (folder/'OK').exists() else None,folder/'NG' if (folder/'NG').exists() else None,doc,cb)
                        new_model=self.model;doc['schema']=3;doc['phase2']=advanced.make_state(advanced.settings(doc),trained,doc.get('phase2'))
                    else:
                        new_model,skipped=recipe.train_isolated([(Path(e['staged']),e['label'],e['mode']) for e in entries],self.model,progress=cb,roi_settings=roi.settings_config(doc['settings']));doc['model']=new_model;trained=new_model
                    if len(skipped)==len(entries):raise ValueError('No feedback images successfully trained; recipe unchanged')
                    cb(0,0,'Saving candidate Recipe revision…');doc=recipe.save(self.recipe_path,doc,'Audited manual feedback training (experimental candidate)')
                    try:self.feedback_report=commit(folder,entries,trained,skipped,doc)
                    except Exception as exc:self.feedback_report={'status':'copy_incomplete','error':str(exc),'entries':[],'folder':str(folder)}
                    if workspace:
                        try:
                            after=ws.refresh(workspace,cfg['root'],True)['revision'];ws.provenance(workspace,'manual_feedback',self.recipe_path,cfg['manifest'],{'before_revision':before,'after_revision':after,'feedback_status':self.feedback_report.get('status'),'staged_sha256':[e['sha256'] for e in entries]})
                        except Exception as exc:self.feedback_report['workspace_warning']=str(exc)
                self.result.emit((new_model,skipped,doc)); return
            if self.job=='export':
                export_timer=timing.Timer('image_export')
                from run_export361 import export_images
                result=export_images(*self.samples,progress=self.training_progress.emit,split_orientation=getattr(self,"export_split",False),within_run=True,merge=getattr(self,"export_merge",False))
                folder,count,errors=result
                try:
                    source=timing.read(self.records) if self.records else None
                    with (Path(folder)/'export.csv').open(encoding='utf-8-sig',newline='') as f:export_rows=list(csv.DictReader(f))
                    report=export_timer.finish('complete' if not errors else 'completed_with_errors',count,export_rows,inspection_report=str(self.records or ''),inspection_elapsed_seconds=source.get('elapsed_seconds') if source else None,inspection_timing_complete=source.get('timing_complete') if source else None,inspection_images=source.get('processed_images') if source else None)
                    timing.write(folder,report,'export_summary')
                    if source and Path(folder)!=Path(self.records):timing.write(folder,source)
                    self.timing_summary=report
                except Exception as exc:self.timing_warning=str(exc)
                self.result.emit(result); return
            self.output.mkdir(parents=True,exist_ok=True); rows=[]; geometry={}; total=len(self.files)
            low,high=self.thresholds; pending=[]; last=time.monotonic()
            # Stream report rows; incomplete runs retain partial records, never a completion marker.
            with (self.output/'results.partial.csv').open('w',newline='',encoding='utf-8-sig') as report, (self.output/'geometry.partial.json').open('w',encoding='utf-8') as geo:
                writer=csv.DictWriter(report,fieldnames=compact.RESULT_FIELDS,extrasaction='ignore'); writer.writeheader(); geo.write('{'); first=True
                for i,f in enumerate(self.files,1):
                    if self.job=='classify': row,g=self.records[f.name],self.samples.get(f.name)
                    else: row,g=compact.inspect_file(f,None,self.overrides.get(f.name,self.mode),self.model)
                    row=compact.classify_row(row,f,low,high); rows.append(row); writer.writerow(row)
                    if g is not None:
                        geo.write(('' if first else ',')+json.dumps(f.name)+':'+json.dumps(g,separators=(',',':'))); first=False
                    pending.append((i,total,f.name,row,g))
                    if len(pending)>=64 or time.monotonic()-last>=.35 or i==total:
                        self.chunk.emit(pending); pending=[]; last=time.monotonic(); report.flush(); geo.flush()
                    if i%100==0:compact.disk_check(self.output,0,reserve=100*1024**2)
                geo.write('}')
            (self.output/'results.partial.csv').replace(self.output/'results.csv'); (self.output/'geometry.partial.json').replace(self.output/'geometry.json')
            if self.recipe_snapshot is not None:
                self.recipe_snapshot['storage_version']=compact.STORAGE_VERSION
                self.recipe_snapshot['compact_source_sha256']=hashlib.sha256(Path(compact.__file__).with_name('compact_inspection.py').read_bytes()).hexdigest()
                (self.output/'recipe_used.json').write_bytes(recipe.encode(self.recipe_snapshot))
            run_checkpoint.write_cells(self.output,rows)
            (self.output/'complete.json').write_text(json.dumps(dict(storage_version=compact.STORAGE_VERSION,images=len(rows))),encoding='utf-8')
            if timer:self.record_timing(timer,'complete',rows)
            self.result.emit((rows,str(self.output)))
        except Exception as e:
            if timer:self.record_timing(timer,'failed',None)
            self.failed.emit(str(e))
    def record_timing(self,timer,status,rows):
        try:
            doc=self.recipe_snapshot or {}; cfg=advanced.settings(doc); lo,hi=self.thresholds
            if cfg.get('mode') in ('advanced_only','ensemble'):lo,hi=advanced.limits(cfg,cfg['model_type'],lo,hi)
            self.timing_summary=timer.finish(status,len(self.files),rows,recipe_name=doc.get('name'),recipe_revision=doc.get('revision'),model_type=cfg.get('model_type'),decision_mode=cfg.get('mode'),normal_threshold=lo,high_ng_threshold=hi,worker_count=cfg.get('workers') if self.job!='classify' else None,inspection_scope=doc.get('inspection_scope'),model_sha256=doc.get('model_sha256'),scope_note='Worker wall time includes file reads, inference and report writing; excludes idle time and image export.' if self.job!='classify' else 'Reclassification only; no image inference.')
            timing.write(self.output,self.timing_summary)
        except Exception as exc:self.timing_warning=str(exc)

class ContributionBar(QWidget):
    def __init__(self,value,limit,parent=None):
        super().__init__(parent); self.value=value; self.limit=limit; self.setMinimumHeight(17)
    def paintEvent(self,event):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w=self.width(); mid=w/2; y=4.; h=max(5.,self.height()-8.)
        from PySide6.QtCore import QRectF
        p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor(theme.color('#343b45'))); p.drawRoundedRect(QRectF(0,y,w,h),3,3)
        length=abs(self.value)/self.limit*max(0.,mid-2)
        if length>0:
            p.setBrush(QColor('#d96066' if self.value>0 else '#419c7b'))
            p.drawRoundedRect(QRectF(mid if self.value>0 else mid-length,y,length,h),2,2)
        p.setPen(QPen(QColor(theme.color('#a4aebb')),1)); p.drawLine(int(mid),1,int(mid),self.height()-1)
        p.end()

class ScoreContributionPanel(QWidget):
    def __init__(self,row,data,current_version,parent=None):
        super().__init__(parent)
        from score_details import ROI_NAMES, FEATURE_NAMES
        layout=QVBoxLayout(self); layout.setContentsMargins(22,18,22,18); layout.setSpacing(10)
        title=QLabel(f"{row.get('cell_id',row.get('filename',''))}  ·  {row.get('orientation',row.get('filename_orientation','UNKNOWN'))}"); title.setObjectName('heading'); layout.addWidget(title)
        meta=QLabel(f"Inspection model v{data['version']}  ·  {row.get('category','Unclassified')}"); meta.setObjectName('muted'); layout.addWidget(meta)
        if current_version!=data['version']:
            stale=QLabel('Showing saved inspection score from an earlier model. Rerun inspection for current-model results.'); stale.setWordWrap(True); theme.local(stale,'color:#e5b56b'); layout.addWidget(stale)
        if row.get('error') or row.get('warning'):
            warning=QLabel('Inspection warning: '+str(row.get('error') or row.get('warning'))); warning.setWordWrap(True); theme.local(warning,'color:#e5b56b'); layout.addWidget(warning)
        limit=max(0.01,max(abs(v) for v in data['roi']))
        c=data.get('roi_config'); active=set(c['active_rois']) if c else set(roi.NAMES)
        if c:layout.addWidget(QLabel(roi.description(c)))
        for key,name,value,terms in zip(roi.NAMES,ROI_NAMES,data['roi'],data['terms']):
            if key not in active:
                label=QLabel(name+' — excluded from model'); label.setObjectName('muted'); layout.addWidget(label); continue
            if c and c['merge_corners'] and key in ('left','right'):name+=' + Corner'
            line=QHBoxLayout(); label=QLabel(name); line.addWidget(label); line.addStretch(); number=QLabel(f'{value:+.3f}'); theme.local(number,'color:'+('#ed858a' if value>0 else '#7ec6a7' if value<0 else '#a0aab8')); line.addWidget(number); layout.addLayout(line)
            bar=ContributionBar(value,limit); bar.setToolTip('Feature contributions (logit): '+', '.join(f'{n}: {t:+.4f}' for n,t in zip(FEATURE_NAMES,terms))); layout.addWidget(bar)
        legend=QHBoxLayout(); a=QLabel('← Lowers NG score'); theme.local(a,'color:#7ec6a7'); legend.addWidget(a); legend.addStretch(); b=QLabel('Raises NG score →'); theme.local(b,'color:#ed858a'); legend.addWidget(b); layout.addLayout(legend)
        calc=QLabel(f"Model bias: {data['bias']:+.4f}    |    Total logit: {data['logit']:+.4f}"); calc.setObjectName('muted'); layout.addWidget(calc)
        sep=QFrame(); sep.setFrameShape(QFrame.Shape.HLine); layout.addWidget(sep)
        result=QHBoxLayout(); result.addWidget(QLabel(tr('Legacy LR Score'))); result.addStretch(); score=QLabel(f"{data['score']:.4f}"); theme.local(score,'font-size:27px;font-weight:600;color:#dce1e8'); result.addWidget(score); layout.addLayout(result)
        note=QLabel('Bars show signed contributions to the model logit, not defect severity or ROI probabilities. The final score is the sigmoid of the total logit.'); note.setWordWrap(True); note.setObjectName('muted'); layout.addWidget(note)

class DecisionScale(QWidget):
    def __init__(self,score,low,high):super().__init__();self.score=score;self.low=low;self.high=high;self.setMinimumHeight(58)
    def paintEvent(self,event):
        p=QPainter(self);w=max(1,self.width()-30);x=15
        for a,b,color in ((0,self.low,'#44866c'),(self.low,self.high,'#b69a50'),(self.high,1,'#ad5057')):p.fillRect(round(x+a*w),16,max(0,round((b-a)*w)),12,QColor(color))
        p.setPen(QPen(QColor(theme.color('#dce1e8')),2));v=round(x+self.score*w);p.drawLine(v,5,v,32);p.setPen(QColor(theme.color('#c2cbd5')));p.drawText(4,47,'0');p.drawText(max(4,round(x+self.low*w)-18),47,f'{self.low:.2f}');p.drawText(min(self.width()-40,round(x+self.high*w)-18),47,f'{self.high:.2f}');p.drawText(self.width()-12,57,'1');p.end()

class AnalysisDialog(QDialog):
    def __init__(self,row,current_version,parent=None):
        super().__init__(parent); self.setWindowTitle('Inspection Analysis'); self.resize(760,720)
        snap=ui.analysis_snapshot(row); a=snap['advanced']; values=snap['scores']; category=row.get('category','Unclassified')
        color={'OK Candidate':'#93d3b4','Need Review':'#e5bc76','High NG Candidate':'#ef9399'}.get(category,'#dce1e8')
        def fmt(v):return '—' if v is None else f'{v:.4f}'
        outer=QVBoxLayout(self); outer.addWidget(panel_heading('INSPECTION ANALYSIS'))
        title=QLabel(f"{row.get('cell_id') or row.get('filename','')} · {row.get('orientation','UNKNOWN')}"); title.setObjectName('heading'); outer.addWidget(title)
        meta=QLabel(f"{snap['mode'].upper()} · Inspection model v{row.get('model_version','—')} · Saved inspection result"); meta.setObjectName('muted'); outer.addWidget(meta)
        if current_version!=row.get('model_version'):
            msg=QLabel('Saved inspection model may differ from the active model. Rerun for current results.'); msg.setWordWrap(True); theme.local(msg,'color:#e5bc76'); outer.addWidget(msg)
        tabs=QTabWidget(); outer.addWidget(tabs,1)
        def page(name):
            scroll=QScrollArea(); scroll.setWidgetResizable(True); body=QWidget(); l=QVBoxLayout(body); l.setSpacing(9); scroll.setWidget(body); tabs.addTab(scroll,name); return l
        def label(l,text,style=None):
            q=QLabel(str(text)); q.setTextFormat(Qt.TextFormat.PlainText); q.setWordWrap(True)
            if style:theme.local(q,style)
            l.addWidget(q); return q
        overview=page('Overview'); overview.addWidget(panel_heading('FINAL DECISION'))
        label(overview,f"{fmt(values[9])}    |    {category.upper()}",f'font-size:25px;font-weight:700;color:{color}')
        label(overview,f"Actual decision reason: {snap['reason']}",'font-size:14px;font-weight:600')
        overview.addWidget(panel_heading('CLASSIFICATION LIMITS · SAVED RESULT'))
        low,high=snap['low'],snap['high']
        if snap['mode']=='advanced_only' and low is not None and high is not None:
            cfg=a.get('settings',{});low,high=advanced.limits(cfg,cfg.get('model_type',a.get('ml_type','')),low,high)
        if low is not None and high is not None and 0<=low<high<=1:
            if snap['mode'] in ('legacy','shadow','advanced_only') and values[9] is not None:overview.addWidget(DecisionScale(values[9],low,high))
            for name,condition,col in [('OK Candidate',f'Score < {low:.4f}','#93d3b4'),('Need Review',f'{low:.4f} ≤ score < {high:.4f}','#e5bc76'),('High NG Candidate',f'Score ≥ {high:.4f}','#ef9399')]:
                line=QHBoxLayout(); q=QLabel(name); theme.local(q,'font-weight:600;color:'+col); line.addWidget(q); line.addStretch(); line.addWidget(QLabel(condition)); overview.addLayout(line)
            label(overview,'Normal threshold = start of review. High NG threshold = start of high-risk classification.','color:#aabac8')
            if snap['mode']=='hybrid':
                label(overview,'These limits apply to ML scores; geometry rules use their own high-risk limit. ROI quality gates may require review regardless of score.','color:#e5bc76')
                rule_high=ui.number(a.get('settings',{}).get('rule_high'))
                if rule_high is not None:label(overview,f'Geometry rule high limit: {rule_high:.4f}')
            elif snap['mode'] in ('advanced_only','ensemble'):
                label(overview,'Active model-specific limits are shown for Advanced Only. Ensemble combines categories; displayed maximum is not a probability.','color:#aabac8')
            else:
                label(overview,'Applied to Legacy LR score when ROI and inspection are valid.'+(' Shadow scores do not change classification.' if snap['mode']=='shadow' else ''),'color:#aabac8')
                if snap['reason']=='Score threshold' and values[3] is not None:
                    v=values[3]; comparison=f'{v:.4f} < {low:.4f}' if v<low else f'{v:.4f} ≥ {high:.4f}' if v>=high else f'{low:.4f} ≤ {v:.4f} < {high:.4f}'
                    label(overview,f'This image: {comparison} → {category}',f'font-weight:600;color:{color}')
        else:label(overview,'Saved classification limits unavailable.')
        label(overview,'Scores are risk indicators, not verified defect probabilities.','color:#aabac8')
        label(overview,f"Strongest available response: {ui.response_label(values[15],row)} (not necessarily the decision trigger)")
        overview.addWidget(panel_heading('INSPECTION SCORES'))
        if snap['mode']=='advanced_only':label(overview,tr('Legacy LR is diagnostic only in Advanced Only mode.'))
        for col,name in [(3,'Legacy LR Score'),(13,ui.advanced_score_name(a.get('ml_type'))),(10,'Edge Deviation'),(11,'Dark Blob'),(12,'Edge Curvature'),(8,'Combined Risk Score')]:
            v=values[col]; line=QHBoxLayout(); line.addWidget(QLabel(tr(name))); line.addStretch(); line.addWidget(QLabel(fmt(v))); overview.addLayout(line)
            if v is not None:
                bar=QProgressBar(); bar.setRange(0,10000); bar.setValue(round(v*10000)); bar.setTextVisible(False); overview.addWidget(bar)
        label(overview,'— = unavailable or disabled. Scores are risk indicators, not verified defect probabilities.','color:#a0aab8')
        if snap['mode']=='shadow':label(overview,f"Experimental comparison: {row.get('hybrid_category','—')} · {row.get('hybrid_reason','—')}",'color:#e5bc76')
        overview.addWidget(panel_heading('DECISION TRACE'))
        for i,step in enumerate(snap['trace'],1):label(overview,f'{i}. {step}')
        overview.addStretch()
        measurements=page('Measurements'); measurements.addWidget(panel_heading('BOUNDARY QUALITY & PHYSICAL MEASUREMENTS'))
        if not a:label(measurements,'No advanced measurements were recorded for this inspection.')
        else:
            span=float(a.get('cell_width_px') or 0); label(measurements,f"ROI support: {fmt(ui.number(a.get('support')))} · cell width: {span:.1f} px · rule high: {a.get('settings',{}).get('rule_high','—')}")
            label(measurements,'Pixel values are estimated from normalized measurements; no millimeter calibration. Support is not a calibrated confidence.')
            for name,m in a.get('measurements',{}).items():
                measurements.addWidget(panel_heading(name.replace('_',' ').title()))
                for key,caption,mult,unit in [('inward','Maximum inward deviation',span,'px'),('outward','Maximum outward deviation',span,'px'),('length','Longest deviation',span,'px'),('area','Deviation area',span*span,'px²'),('blob_area','Dark blob area',span*span,'px²'),('curvature','Curvature index',1,''),('support','Boundary support',1,'')]:
                    if key in m:label(measurements,f'{caption}: {float(m[key])*mult:.4f} {unit}')
            if parent is not None:
                self.measure_view=ImageView();self.measure_view.setMinimumHeight(280);self.measure_view.set_file(None,'Open Measurements to generate overlay');measurements.addWidget(self.measure_view)
                self.measure_worker=None;self.measure_started=False
                def load_measure(index):
                    if index!=1 or self.measure_started:return
                    self.measure_started=True
                    try:
                        name=row['filename'];self.measure_worker=PreviewWorker(name,parent.files[name],row,parent.geometry.get(name),(True,True,True),100,self);self.measure_view.set_file(None,'Generating overlay…');self.measure_worker.ready.connect(self.measure_ready,Qt.ConnectionType.QueuedConnection);self.measure_worker.finished.connect(self.measure_done,Qt.ConnectionType.QueuedConnection);self.measure_worker.start()
                    except Exception as exc:self.measure_worker=None;self.measure_view.set_file(None,'Overlay unavailable: '+str(exc))
                tabs.currentChanged.connect(load_measure)
        measurements.addStretch()
        ml=page('ML Analysis'); ml.addWidget(panel_heading('LEGACY LR CONTRIBUTIONS'))
        try:
            data=json.loads(row.get('score_details') or '{}')
            if not data:raise ValueError('No saved contribution data')
            ml.addWidget(ScoreContributionPanel(row,data,current_version))
        except (ValueError,TypeError,KeyError) as exc:label(ml,'Contribution details unavailable: '+str(exc))
        ml.addWidget(panel_heading('ADVANCED FEATURE MODEL'))
        label(ml,f"Model type: {a.get('ml_type') or 'Not trained / unavailable'} · score: {fmt(values[13])} · calibrated: {a.get('ml_calibrated',False)}")
        label(ml,'Advanced model feature attribution is not recorded. No per-feature contribution is inferred.')
        ml.addStretch()
        buttons=QHBoxLayout(); copy=QPushButton('Copy details'); copy.clicked.connect(lambda:QApplication.clipboard().setText(json.dumps(row,ensure_ascii=False,indent=2,default=str))); buttons.addWidget(copy); buttons.addStretch(); close=QPushButton(tr('Close')); close.clicked.connect(self.reject); buttons.addWidget(close); outer.addLayout(buttons)

    @Slot(object,object,str)
    def measure_ready(self,key,image,error):
        if image is None:self.measure_view.set_file(None,error)
        else:self.measure_view.set_image(image)
    @Slot()
    def measure_done(self):
        w=self.measure_worker;self.measure_worker=None
        if w:w.deleteLater()
    def reject(self):
        if getattr(self,'measure_worker',None) is not None:return
        super().reject()
    def closeEvent(self,event):
        if getattr(self,'measure_worker',None) is not None:event.ignore();return
        super().closeEvent(event)

class ThresholdDialog(QDialog):
    def __init__(self,low,high,records,total,parent=None,scope="Global"):
        super().__init__(parent); self.setWindowTitle(scope+' Threshold Settings'); self.resize(630,430)
        self.records=records; self.total=total; self.ticks=ui.linked(round(low*10000),round(high*10000),'low',round(low*10000)); self.spins={}; self.sliders={}
        layout=QVBoxLayout(self); layout.setSpacing(12)
        for key,title,color in [('low','Normal Threshold','#93d3b4'),('high','High NG Threshold','#ee969d')]:
            line=QHBoxLayout(); label=QLabel(title); theme.local(label,'font-weight:600;color:'+color); line.addWidget(label); line.addStretch()
            spin=QDoubleSpinBox(); spin.setRange(0,1); spin.setDecimals(4); spin.setSingleStep(.0001); spin.setKeyboardTracking(False); line.addWidget(spin); layout.addLayout(line)
            slider=QSlider(Qt.Orientation.Horizontal); slider.setRange(0,10000); slider.setSingleStep(1); slider.setPageStep(100); slider.setTickInterval(2500); slider.setTickPosition(QSlider.TickPosition.TicksBelow); layout.addWidget(slider)
            scale=QHBoxLayout()
            for text in ('0.00','0.25','0.50','0.75','1.00'):
                scale.addWidget(QLabel(text));
                if text!='1.00':scale.addStretch()
            layout.addLayout(scale); self.spins[key]=spin; self.sliders[key]=slider
            spin.valueChanged.connect(lambda v,k=key:self.change(k,round(v*10000))); slider.valueChanged.connect(lambda v,k=key:self.change(k,v))
        tip=QLabel('Normal Threshold: minimum score for review. High NG Threshold: minimum ML score for High NG. Editing '+scope+' limits. Geometry rules and quality gates may override scores.'); tip.setWordWrap(True); tip.setObjectName('muted'); layout.addWidget(tip)
        layout.addWidget(QLabel(scope+' score threshold ranges'))
        self.range_bar=QWidget(); self.range_layout=QHBoxLayout(self.range_bar); self.range_layout.setContentsMargins(0,0,0,0); self.range_layout.setSpacing(0); self.parts=[]
        for color in ('#367c60','#a5823e','#a94e58'):
            part=QFrame(); part.setFixedHeight(22); theme.local(part,'background:'+color); self.range_layout.addWidget(part); self.parts.append(part)
        layout.addWidget(self.range_bar); self.ranges=QLabel(); layout.addWidget(self.ranges)
        self.impact=QLabel(); self.impact.setWordWrap(True); layout.addWidget(self.impact)
        note=QLabel('Thresholds stay linked with a minimum gap of 0.0001. Preview uses actual stored inspection decisions, including Hybrid rules and inspection errors. Apply changes thresholds only; use Reclassify when available to update results.'); note.setWordWrap(True); note.setObjectName('muted'); layout.addWidget(note)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel|QDialogButtonBox.StandardButton.RestoreDefaults); buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.accept); buttons.rejected.connect(self.reject); buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.reset); layout.addWidget(buttons)
        self.timer=QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(150); self.timer.timeout.connect(self.update_preview)
        self.sync(); self.update_preview()
    def values(self):return tuple(x/10000 for x in self.ticks)
    def change(self,key,v):
        self.ticks=ui.linked(*self.ticks,key,v); self.sync(); self.timer.start()
    def reset(self):
        self.ticks=(2000,8000); self.sync(); self.timer.start()
    def sync(self):
        for key,v in zip(('low','high'),self.ticks):
            with QSignalBlocker(self.spins[key]), QSignalBlocker(self.sliders[key]):
                self.spins[key].setValue(v/10000); self.sliders[key].setValue(v)
        l,h=self.ticks
        for i,span in enumerate((l,h-l,10000-h)):
            self.parts[i].setVisible(span>0); self.range_layout.setStretch(i,span)
        lo,hi=self.values(); self.ranges.setText(f'OK < {lo:.4f}   |   Review: {lo:.4f} ≤ score < {hi:.4f}   |   High NG ≥ {hi:.4f}')
        if self.records:self.impact.setText('Updating classification preview…')
    def update_preview(self):
        if not self.records:self.impact.setText('Inspect images to preview classification counts.');return
        counts=ui.preview(self.records,*self.values()); self.impact.setText(f'Preview ({len(self.records):,} inspected / {self.total:,} loaded):  '+ '  |  '.join(f'{k}: {v:,}' for k,v in counts.items())+f'  |  Pending: {max(0,self.total-len(self.records)):,}')

class Window(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('Rework Vision  |  3.6.4.5 Experimental'); self.resize(min(1600,self.screen().availableGeometry().width()-20),min(900,self.screen().availableGeometry().height()-40)); self.setWindowIcon(QIcon(str(polish.ROOT/'rework.ico')))
        self.phase_state=None; self.geometry={}; self.last_export=None; self.preview_key=None; self.last_follow=0.; self.run_started=0.; self.files={}; self.records={}; self.record_outputs={}; self.labels={}; self.label_hashes361={}; self.pending=set(); self.overrides={}; self.source=None; self.output=None; self.run_output=None; self.worker=None; self.model=learning.load(); self.shown=None; self.focused=None; self.saved_sizes=None; self.table_sizes=None; self.bottom_sizes=None; self.sort_col=None; self.sort_order=Qt.SortOrder.AscendingOrder; self.rows={}; self.completed=False; self.shortcuts={}
        try:
            from resource_center3642 import auto_connect
            resource_start=auto_connect()
        except Exception as e:resource_start={'status':'Choose manually','reason':str(e)}
        self.paths=Paths(); self.settings=QSettings('ReworkVision','Thresholds'); self.low=float(self.settings.value('low',.2)); self.high=float(self.settings.value('high',.8))
        try:validate(self.low,self.high)
        except ValueError:self.low,self.high=.2,.8
        self.recipe_path=None; self.recipe_doc=None; self.run_recipe=None
        self.profile=self.settings.value('performance_profile','Balanced'); self.profile=self.profile if self.profile in resources.PROFILES else 'Balanced'
        self.performance_config=self.load_profile(self.profile);self.preview_worker=None;self.preview_pending=None;self.preview_cache=resources.ByteCache(self.performance_config['cache']*1024**2);self._syncing=False;self._result_identity=None;self._active_identity=None;self._mixed_results=False;self._last_summary=0.;self._metadata={};self._last_progress=0.;self._last_disk=0.;self._disk_text='';self._peak_ram=0
        self.build(); self.apply_profile(); self.restore_workspace();self.detail_tab_changed(self.detail_tabs.currentIndex()); self.refresh_model(); self.update_controls()
        try:
            if ws.active():wqt.update_resource_settings(ws.active())
            wqt.apply_preferences(self)
        except Exception as e:self.say("Workspace preferences: "+str(e))
        self.workspace_monitor=workspace_ui364.Monitor(self)
        if resource_start.get('status')=='Auto-connected':self.say("Workspace auto-connected: "+resource_start['workspace'])
        elif resource_start.get('status')=='Choose manually':self.say("Workspace needs manual selection: "+str(resource_start))
    def button(self,text,fn,layout,primary=False):
        b=QPushButton(text); b.clicked.connect(fn); layout.addWidget(b)
        if primary:b.setObjectName('primary')
        return b
    def build(self):
        root=QWidget(); self.setCentralWidget(root); outer=QVBoxLayout(root); outer.setContentsMargins(8,6,8,6); outer.setSpacing(5)
        top=QHBoxLayout(); title=QLabel('REWORK VISION'); title.setObjectName('heading'); top.addWidget(title); top.addSpacing(12)
        self.recipe_btn=QPushButton(tr('Recipe')); top.addWidget(self.recipe_btn); self.recipe_menu=QMenu(self)
        self.recipe_actions={}
        groups=[('FILE MANAGEMENT', [('new','New Recipe',self.new_recipe,'SP_FileIcon'),('open','Open Recipe',self.open_recipe,'SP_DialogOpenButton'),('save','Save Recipe',self.save_recipe,'SP_DialogSaveButton'),('save_as','Save Recipe As',self.save_recipe_as,'SP_FileDialogNewFolder')]),('INSPECTION CONFIGURATION',[('roi','ROI Settings…',self.roi_dialog,'SP_DesktopIcon'),('inspection','Inspection Settings…',self.advanced_dialog,'SP_FileDialogDetailedView')]),('MODEL DEVELOPMENT',[('train','Train Advanced Model…',self.advanced_train_dialog,'SP_ComputerIcon'),('refit','Fit Selected Model from Cached Features…',self.refit_dialog,'SP_BrowserReload'),('compare','Compare Models / Validation…',self.validation_dialog,'SP_FileDialogContentsView'),('validation_resume','Resume Validation / Recover Report…',self.validation_resume_dialog,'SP_BrowserReload'),('validation_partial','Save Partial Validation CSV…',self.validation_partial_dialog,'SP_DialogSaveButton'),('optimizer','Validation Optimizer…',self.optimizer_dialog,'SP_FileDialogDetailedView'),('import_model','Import Trained Model from Recipe…',self.import_model_dialog,'SP_DialogOpenButton'),('validation_history','Open Previous Validation…',self.open_validation_history,'SP_FileDialogListView'),('calibrate','Calibrate Model Score…',self.calibration_dialog,'SP_BrowserReload')]),('RECIPE INFORMATION',[('about','About Rework Vision',self.about_dialog,'SP_MessageBoxInformation'),('history','Version History…',self.recipe_history,'SP_FileDialogListView'),('info','Recipe Information…',self.recipe_info,'SP_MessageBoxInformation')])]
        for title,actions in groups:
            add_menu_group(self.recipe_menu,tr(title))
            for key,label,fn,icon in actions:
                self.recipe_actions[key]=self.recipe_menu.addAction(self.style().standardIcon(getattr(QStyle.StandardPixmap,icon)),tr(label),fn)
        self.recipe_btn.setMenu(self.recipe_menu)
        self.settings_btn=QPushButton(tr("Settings")); top.addWidget(self.settings_btn); settings_menu=QMenu(self.settings_btn); settings_menu.addAction(tr("Default Paths…"),self.default_paths_dialog); self.settings_btn.setMenu(settings_menu); self.settings_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView))
        self.recent_menu=self.recipe_menu.addMenu(tr("Recent Recipes")); self.recent_menu.aboutToShow.connect(self.refresh_recent_recipes)
        self.open_btn=self.button(tr('Open folder'),self.open_folder,top); self.output_btn=self.button(tr('Output'),self.choose_output,top)
        self.validation_btn=self.button(tr('Validation'),self.validation_dialog,top); self.export_btn=QPushButton(tr('Export results')); top.addWidget(self.export_btn); self.export_menu=QMenu(self.export_btn); self.export_latest=self.export_menu.addAction(tr('Export latest results'),self.export_dialog); self.export_saved=self.export_menu.addAction(tr('Open saved results…'),self.open_saved_results); self.export_btn.setMenu(self.export_menu)
        top.addStretch()
        self.table_btn=self.button(tr('Hide table'),self.toggle_table,top); self.bottom_btn=self.button(tr('Hide details'),self.toggle_bottom,top); outer.addLayout(top)
        self.restructure_menus(settings_menu);self.recipe_btn.hide();self.settings_btn.hide()
        paths=QHBoxLayout(); self.path_label=QLabel(tr('No image folder selected')); self.path_label.setObjectName('muted'); self.path_label.setMinimumWidth(0); self.path_label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred); paths.addWidget(self.path_label,1)
        outer.addLayout(paths)
        from hybrid_policy import MODES as inspection_engines
        engine_line=QHBoxLayout();engine_line.addWidget(QLabel(tr('Inspection Engine')));self.engine_selector=QComboBox()
        for engine in inspection_engines:self.engine_selector.addItem(tr(engine),engine)
        self.engine_selector.setCurrentIndex(0);engine_line.addWidget(self.engine_selector,1)
        self.engine_config=QPushButton(tr('Engine Configuration…'));self.engine_config.clicked.connect(lambda:self.hybrid_shadow_dialog(self.engine_selector.currentData()));engine_line.addWidget(self.engine_config)
        self.engine_notice=QLabel(tr('ML operational / Hybrid shadow'));engine_line.addWidget(self.engine_notice);outer.addLayout(engine_line)
        dashboard=QFrame(); self.recipe_dashboard=dashboard; theme.local(dashboard,'QFrame#recipeDashboard {background:#263b4d;border-radius:6px;} QLabel {background:transparent;}'); dashboard.setObjectName('recipeDashboard'); dl=QVBoxLayout(dashboard); dl.setContentsMargins(12,7,12,7); dl.setSpacing(4)
        line=QHBoxLayout(); line.setSpacing(5); self.model_label=QLabel(); self.model_label.setTextFormat(Qt.TextFormat.PlainText); self.model_label.setWordWrap(True); self.model_label.setMinimumWidth(0); theme.local(self.model_label,'font-size:18px;font-weight:700;color:#eef5fc'); line.addWidget(self.model_label,1); self.recipe_status=QLabel(); line.addWidget(self.recipe_status); self.recipe_inline_limits=QLabel(); self.recipe_inline_limits.setTextFormat(Qt.TextFormat.PlainText); line.addWidget(self.recipe_inline_limits); self.dashboard_toggle=QPushButton(tr('Collapse')); self.dashboard_toggle.setCheckable(True); line.addWidget(self.dashboard_toggle); self.dashboard_hide=QToolButton(); self.dashboard_hide.setText(tr('Hide')); self.dashboard_hide.clicked.connect(lambda:self.set_recipe_panel_mode('hidden')); line.addWidget(self.dashboard_hide); dl.addLayout(line)
        self.dashboard_body=QWidget(); theme.local(self.dashboard_body,'background:transparent'); dg=QGridLayout(self.dashboard_body); dg.setContentsMargins(0,0,0,0); self.dashboard_values={}
        for i,(key,label,color) in enumerate((('mode','Inspection Mode','#9ed5ff'),('model','Active ML Model','#9ed5ff'),('version','Recipe / Model','#eef5fc'),('ok','Trained OK','#91d3ac'),('ng','Trained NG','#f0a09c'),('roi','Inspection Features','#eef5fc'))):
            column=QVBoxLayout(); column.setSpacing(1); cap=QLabel(tr(label)); theme.local(cap,'color:#a4c2d8;font-size:11px'); column.addWidget(cap); val=QLabel('—'); theme.local(val,'font-size:16px;font-weight:600;color:'+color); val.setWordWrap(True); column.addWidget(val); dg.addLayout(column,i//6,i%6); self.dashboard_values[key]=val
        dl.addWidget(self.dashboard_body); outer.addWidget(dashboard)
        self.dashboard_toggle.toggled.connect(lambda checked:self.set_recipe_panel_mode('compact' if checked else 'expanded')); self.dashboard_toggle.clicked.connect(lambda _=False:self.set_recipe_panel_mode('compact') if self.recipe_panel_mode=='hidden' else None)
        progressline=QHBoxLayout(); self.progress=QProgressBar(); self.progress.setTextVisible(False); self.progress.setRange(0,100); progressline.addWidget(self.progress,1); self.count=QLabel('0 / 0'); progressline.addWidget(self.count); self.cancel_btn=QPushButton(tr('Cancel inspection')); self.cancel_btn.clicked.connect(self.cancel_inspection);progressline.addWidget(self.cancel_btn);self.cancel_btn.hide(); outer.addLayout(progressline)
        self.current=QLabel(tr('Ready · Open an image folder')); self.current.setObjectName('muted'); outer.addWidget(self.current)
        self.main_split=QSplitter(Qt.Orientation.Horizontal); self.main_split.setHandleWidth(7); outer.addWidget(self.main_split,1)
        self.left_split=QSplitter(Qt.Orientation.Vertical); self.left_split.setHandleWidth(7); self.main_split.addWidget(self.left_split)
        image_panel=QWidget(); il=QVBoxLayout(image_panel); il.setContentsMargins(0,0,0,0); il.setSpacing(5)
        il.addWidget(panel_heading(tr('INSPECTION WORKSPACE'))); heading=QHBoxLayout(); self.preview_title=QLabel(tr('No image selected')); self.preview_title.setObjectName('imageHeading'); heading.addWidget(self.preview_title); heading.addStretch(); il.addLayout(heading)
        self.image_split=QSplitter(Qt.Orientation.Horizontal); self.image_split.setHandleWidth(7); self.image_split.setChildrenCollapsible(False); il.addWidget(self.image_split,1)
        self.views=[Viewer(tr(t)) for t in ('Original','Inspection Overlay')]
        for v in self.views:self.image_split.addWidget(v); v.focusRequested.connect(self.focus_view); v.fitAllRequested.connect(self.fit_all); v.resetLayoutRequested.connect(self.reset_layout)
        self.layers=[]
        viewer_tools=QHBoxLayout(); self.sync_views=QCheckBox(tr('Sync zoom / pan'));self.sync_views.setChecked(True);viewer_tools.addWidget(self.sync_views);self.button(tr('Fit all'),self.fit_all,viewer_tools);self.button(tr('Compare TOP / BOTTOM'),self.compare_pair,viewer_tools);self.button(tr('Jump to response'),self.jump_response,viewer_tools);viewer_tools.addStretch();viewer_tools.addWidget(QLabel(tr('Heat opacity')));self.opacity=QSlider(Qt.Orientation.Horizontal);self.opacity.setRange(0,100);self.opacity.setValue(100);self.opacity.setMaximumWidth(100);self.opacity.setToolTip('Heatmap opacity: 0–100%. ROI and recorded response boxes remain visible.');self.opacity.valueChanged.connect(lambda _:self.opacity_timer.start());self.opacity_timer=QTimer(self);self.opacity_timer.setSingleShot(True);self.opacity_timer.setInterval(200);self.opacity_timer.timeout.connect(self.layer_changed);viewer_tools.addWidget(self.opacity);il.addLayout(viewer_tools)
        for v in self.views:
            v.view.zoomChanged.connect(lambda _,v=v:self.sync_view(v.view))
            v.view.horizontalScrollBar().valueChanged.connect(lambda _,v=v:self.sync_view(v.view))
            v.view.verticalScrollBar().valueChanged.connect(lambda _,v=v:self.sync_view(v.view))
        self.views[1].menu.addSeparator()
        for label in ('Show ROI','Show Heat Map','Show Defect Boxes'):
            act=self.views[1].menu.addAction(label); act.setCheckable(True); act.setChecked(True); act.toggled.connect(self.layer_changed); self.layers.append(act)
        legend=QLabel('ROI: cyan / corner: amber    •    Heat map: warm = stronger local response    •    Wheel: zoom  |  Drag: pan  |  Right-click: options'); legend.setObjectName('muted'); il.addWidget(legend); self.left_split.addWidget(image_panel)
        self.bottom_split=QSplitter(Qt.Orientation.Horizontal); self.bottom_split.setHandleWidth(7); self.left_split.addWidget(self.bottom_split); self.detail_tabs=QTabWidget(); self.bottom_split.addWidget(self.detail_tabs)
        panel=QWidget(); l=QVBoxLayout(panel); l.setContentsMargins(0,0,0,0); l.addWidget(panel_heading(tr('IMAGE DETAILS'))); self.details=polish.Details(); row=QHBoxLayout(); self.button(tr('Copy Cell ID'),lambda:self.details.copy_field('cell_id'),row); self.button(tr('Copy Filename'),lambda:self.details.copy_field('filename'),row); l.addLayout(row); l.addWidget(self.details,1); self.detail_tabs.addTab(panel,tr('Image Details'))
        panel=QWidget(); l=QVBoxLayout(panel); l.setContentsMargins(0,0,0,0); l.addWidget(panel_heading(tr('LIVE LOG'))); self.log=polish.LiveLog(); row=QHBoxLayout(); filt=QComboBox(); filt.addItems(['All','Review / NG','WARNING','ERROR','INFO','SUCCESS']); filt.currentTextChanged.connect(self.log.set_filter); row.addWidget(filt,1); auto=QCheckBox(tr('Auto-scroll')); auto.setChecked(True); auto.toggled.connect(lambda v:setattr(self.log,'auto',v)); row.addWidget(auto); l.addLayout(row); row=QHBoxLayout(); self.button(tr('Copy Log'),self.log.copy_log,row); self.button(tr('Clear View'),self.log.clear_view,row); l.addLayout(row); l.addWidget(self.log,1); self.detail_tabs.addTab(panel,tr('Live Log'));self.trace=QPlainTextEdit();self.trace.setReadOnly(True);self.detail_tabs.addTab(self.trace,tr('Decision Trace'));self.detail_tabs.currentChanged.connect(self.detail_tab_changed)
        self.right=QWidget(); rl=QVBoxLayout(self.right); rl.setContentsMargins(5,0,0,0); rl.setSpacing(6); self.main_split.addWidget(self.right)
        rh=QHBoxLayout(); t=panel_heading(tr('IMAGE QUEUE')); rh.addWidget(t,1); rh.addStretch(); self.reload_btn=self.button(tr('Reload'),self.reload,rh); rl.addLayout(rh)
        row=QHBoxLayout(); row.addWidget(QLabel(tr('Direction'))); self.mode=QComboBox(); self.mode.addItems(MODES); self.mode.currentTextChanged.connect(self.recipe_dirty); self.mode.currentTextChanged.connect(self.direction_changed); row.addWidget(self.mode,1); rl.addLayout(row)
        self.search=QLineEdit(); self.search.setPlaceholderText(tr('Search Cell ID…')); self.search.setClearButtonEnabled(True); self.search.addAction(search_icon(),QLineEdit.ActionPosition.LeadingPosition); rl.addWidget(self.search); self.visible_count=QLabel("0 / 0 images visible"); self.visible_count.setObjectName("muted"); rl.addWidget(self.visible_count); self.search_timer=QTimer(self); self.search_timer.setSingleShot(True); self.search_timer.setInterval(180); self.search_timer.timeout.connect(self.refresh_queue); self.search.textChanged.connect(lambda _: (self.search_timer.start(), self.update_controls())); self.filter=QComboBox(); self.filter.addItems([tr(v) for v in ['All images','Needs review (all)','Failed / invalid geometry','ROI review','OK Candidate','Need Review','High NG Candidate']]); self.filter.currentIndexChanged.connect(self.refresh_queue); rl.addWidget(self.filter)
        filters=QHBoxLayout();self.orientation_filter=QComboBox();self.orientation_filter.addItems([tr(v) for v in ['All views','TOP','BOTTOM','UNKNOWN']]);self.orientation_filter.currentIndexChanged.connect(self.refresh_queue);filters.addWidget(self.orientation_filter);self.lot_filter=QLineEdit();self.lot_filter.setPlaceholderText('Lot ID');self.lot_filter.setClearButtonEnabled(True);self.lot_filter.textChanged.connect(lambda _:self.search_timer.start());filters.addWidget(self.lot_filter);self.source_filter=QLineEdit();self.source_filter.setPlaceholderText('Source folder');self.source_filter.setClearButtonEnabled(True);self.source_filter.textChanged.connect(lambda _:self.search_timer.start());filters.addWidget(self.source_filter);self.label_filter=QComboBox();self.label_filter.addItems([tr(v) for v in ['All labels','Unreviewed','Marked OK','Marked NG']]);self.label_filter.currentIndexChanged.connect(self.refresh_queue);filters.addWidget(self.label_filter);rl.addLayout(filters)
        self.queue_summary=QLabel(''); rl.addWidget(self.queue_summary)
        limits_row=QHBoxLayout(); self.threshold_label=QLabel();self.threshold_label.setWordWrap(True);limits_row.addWidget(self.threshold_label,2);self.active_limit_values=[]
        for label,color in (('Normal','#91d3ac'),('High NG','#f0a09c')):
            block=QFrame(); theme.local(block,'QFrame {background:#172129;border-radius:5px;} QLabel {background:transparent;}'); bl=QVBoxLayout(block); bl.setContentsMargins(8,3,8,3); bl.addWidget(QLabel(tr(label))); val=QLabel(); theme.local(val,'font-size:16px;font-weight:700;color:'+color); bl.addWidget(val); limits_row.addWidget(block,1); self.active_limit_values.append(val)
        self.recipe_limits_body=QWidget(); limits_row.setContentsMargins(0,0,0,0); self.recipe_limits_body.setLayout(limits_row); dl.addWidget(self.recipe_limits_body);self.threshold_detail=QLabel(dashboard);self.threshold_detail.setWordWrap(True);self.threshold_detail.setObjectName('muted');self.threshold_detail.hide();self.update_threshold_label();self.set_recipe_panel_mode(str(self.settings.value('recipe_panel_mode','compact')),refresh=False)
        self.category_summary=QLabel(''); self.category_summary.setObjectName('summary'); self.category_summary.setWordWrap(True); self.category_summary.setTextFormat(Qt.TextFormat.RichText); rl.addWidget(self.category_summary); quick=QHBoxLayout();self.quick_buttons=[]
        for label,index in [('All',0),('OK',4),('Review',5),('High NG',6)]:self.quick_buttons.append(self.button(tr(label),lambda checked=False,i=index:self.filter.setCurrentIndex(i),quick))
        rl.addLayout(quick);self.stale_label=QLabel('');self.stale_label.setWordWrap(True);theme.local(self.stale_label,'color:#e5bc76;font-weight:600');self.stale_label.hide();rl.addWidget(self.stale_label)
        controls=QGridLayout(); controls.setContentsMargins(0,0,0,0); controls.setHorizontalSpacing(4); controls.setVerticalSpacing(4)
        for col in range(4): controls.setColumnStretch(col,1)
        self.run_btn=QPushButton(tr('Run inspection')); self.run_btn.setObjectName('primary'); controls.addWidget(self.run_btn,0,0,1,2)
        self.run_menu=QMenu(self.run_btn); self.run_selected_action=self.run_menu.addAction(tr('Inspect selected images'),lambda:self.run_inspection(True)); self.run_all_action=self.run_menu.addAction(tr('Inspect all images'),lambda:self.run_inspection(False)); self.resume_action=self.run_menu.addAction(tr('Resume interrupted inspection…'),self.resume_dialog); self.run_btn.setMenu(self.run_menu); self.run_btn.setToolTip('Inspect selected visible rows, or all loaded images (including filtered rows).')
        self.threshold_btn=QPushButton(tr('Thresholds')); self.threshold_btn.clicked.connect(self.edit_thresholds); controls.addWidget(self.threshold_btn,0,2)
        self.reclass_btn=QPushButton(tr('Reclassify')); self.reclass_btn.clicked.connect(self.reclassify); controls.addWidget(self.reclass_btn,0,3)
        self.ok_btn=QPushButton(tr('Mark OK')); self.ok_btn.clicked.connect(lambda:self.mark('OK')); self.ok_btn.setObjectName('markOK'); controls.addWidget(self.ok_btn,1,0)
        self.ng_btn=QPushButton(tr('Mark NG')); self.ng_btn.clicked.connect(lambda:self.mark('NG')); self.ng_btn.setObjectName('markNG'); controls.addWidget(self.ng_btn,1,1)
        self.clear_btn=QPushButton(tr('Clear Label')); self.clear_btn.clicked.connect(lambda:self.mark(None)); controls.addWidget(self.clear_btn,1,2)
        self.train_btn=QPushButton(tr('Train Model')); self.train_menu=QMenu(self.train_btn); self.train_pending_action=self.train_menu.addAction(tr('Train labeled images'),self.train_model); self.batch_action=self.train_menu.addAction(tr('Batch training…'),self.batch_dialog); self.train_btn.setMenu(self.train_menu); self.train_btn.setObjectName('primary'); controls.addWidget(self.train_btn,1,3)
        buttons=(self.run_btn,self.threshold_btn,self.reclass_btn,self.ok_btn,self.ng_btn,self.clear_btn,self.train_btn)
        for b in buttons:b.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
        # Equal minimum widths plus equal stretch keep the columns aligned while resizing.
        minimum=max(b.sizeHint().width() for b in buttons[1:])
        minimum=max(minimum,(self.run_btn.sizeHint().width()-controls.horizontalSpacing()+1)//2)
        for col in range(4):controls.setColumnMinimumWidth(col,minimum)
        self.clear_btn.setToolTip('Clear queued labels only; does not delete existing trained samples.')
        rl.addLayout(controls)
        summary=QHBoxLayout(); summary.setContentsMargins(0,0,0,0)
        self.training_summary=QLabel(''); self.training_summary.setObjectName('muted'); self.training_summary.setWordWrap(True); summary.addWidget(self.training_summary,1)
        self.follow=QCheckBox(tr('Follow inspection')); self.follow.setChecked(False); summary.addWidget(self.follow,0,Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter); rl.addLayout(summary)
        self.table=QueueTable(self); self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows); self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection); self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers); self.table.setAlternatingRowColors(True); self.table.verticalHeader().hide(); self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for i,w in enumerate(ui.WIDTHS):self.table.setColumnWidth(i,w)
        self.table.horizontalHeader().setSectionsClickable(True); self.table.horizontalHeader().sectionClicked.connect(self.sort_header); self.table.horizontalHeader().setSortIndicatorShown(False); self.selection_timer=QTimer(self);self.selection_timer.setSingleShot(True);self.selection_timer.setInterval(75);self.selection_timer.timeout.connect(self.selection_changed);self.table.itemSelectionChanged.connect(lambda:self.selection_timer.start()); self.table.currentItemChanged.connect(lambda *_:self.selection_timer.start()); self.table.cellDoubleClicked.connect(self.show_score_details); self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu); self.table.customContextMenuRequested.connect(self.table_context); self.table.setToolTip("Ctrl/Shift: select multiple rows · Right-click: label · Double-click: score details"); rl.addWidget(self.table,1)
        self.setup_columns();self.finish_menu_setup()
        self.resource_label=QLabel('Resources: —');self.statusBar().addPermanentWidget(self.resource_label);self.resource_label.setToolTip('System CPU / RAM, process RSS, free output disk space')
        self.operation_label=QLabel(tr('Ready'));self.statusBar().addPermanentWidget(self.operation_label)
        self.resource_timer=QTimer(self);self.resource_timer.timeout.connect(self.poll_resources)
        self.layout_timer=QTimer(self);self.layout_timer.setSingleShot(True);self.layout_timer.setInterval(600);self.layout_timer.timeout.connect(self.save_workspace)
        for splitter in (self.main_split,self.left_split,self.image_split):splitter.splitterMoved.connect(lambda *_:self.layout_timer.start())
        for menu in (self.recipe_menu,self.run_menu,self.train_menu,self.export_menu):menu_icons(menu)
        for button,icon in ((self.recipe_btn,'SP_FileDialogDetailedView'),(self.open_btn,'SP_DialogOpenButton'),(self.output_btn,'SP_DirIcon'),(self.validation_btn,'SP_FileDialogInfoView'),(self.export_btn,'SP_DialogSaveButton'),(self.run_btn,'SP_MediaPlay'),(self.train_btn,'SP_ComputerIcon'),(self.reload_btn,'SP_BrowserReload')):button.setIcon(self.style().standardIcon(getattr(QStyle.StandardPixmap,icon)))
        for b in self.findChildren(QPushButton):polish.polish_button(b)
        minimum=max(minimum,max(b.sizeHint().width() for b in buttons[1:]))
        for col in range(4):controls.setColumnMinimumWidth(col,minimum)
        self.main_split.setStretchFactor(0,4); self.main_split.setStretchFactor(1,2); self.main_split.setSizes([1050,520]); self.left_split.setSizes([620,200]); self.image_split.setSizes([510,510]); self.bottom_split.setSizes([500,500]); self.left_split.setStretchFactor(0,4); self.left_split.setStretchFactor(1,1)
        self.creator_credit = QLabel('Created By Yeram Hwang')
        self.creator_credit.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        theme.local(self.creator_credit,'color:#a0aab8; background:transparent; padding-right:8px; font-size:11px;')
        self.statusBar().addPermanentWidget(self.creator_credit)
        self.statusBar().showMessage('Offline prototype · not a production release decision')
        for key,fn in [('Ctrl+O',self.open_folder),('Ctrl+Return',self.run_btn.showMenu),('Ctrl+T',self.toggle_table),('Ctrl+D',self.toggle_bottom),('Alt+Down',lambda:self.navigate(1)),('Alt+Up',lambda:self.navigate(-1)),('Ctrl+Shift+O',lambda:self.mark('OK')),('Ctrl+Shift+N',lambda:self.mark('NG')),('Ctrl+Shift+C',self.copy_selected_ids)]:
            a=QAction(self); a.setShortcut(QKeySequence(key)); a.triggered.connect(fn); self.addAction(a); self.shortcuts[key]=a
    def restructure_menus(self,settings_menu):
        # Preserve QAction objects: all existing enable/disable checks still apply.
        for a in list(self.recipe_menu.actions()):self.recipe_menu.removeAction(a)
        bar=self.menuBar();self.top_menus={}
        def create(name):
            m=bar.addMenu(tr(name));self.top_menus[name]=m;return m
        def group(m,title,keys):
            add_menu_group(m,tr(title))
            for k in keys:m.addAction(self.recipe_actions[k])
        def action(m,text,fn):return m.addAction(tr(text),fn)
        m=create('File');add_menu_group(m,tr('IMAGE MANAGEMENT'));self.file_open_action=action(m,tr('Open Image Folder…'),self.open_folder);self.file_reload_action=action(m,tr('Reload Images'),self.reload);self.file_output_action=action(m,tr('Set Output Folder…'),self.choose_output);add_menu_group(m,tr('RESULT MANAGEMENT'));m.addAction(self.export_latest);m.addAction(self.export_saved)
        bar.addMenu(self.recipe_menu);self.recipe_menu.setTitle(tr('Recipe'));self.top_menus['Recipe']=self.recipe_menu
        group(self.recipe_menu,tr('FILE MANAGEMENT'),('new','open','save','save_as'));self.recipe_menu.addMenu(self.recent_menu);add_menu_group(self.recipe_menu,tr('DEFAULT RECIPE'));action(self.recipe_menu,tr('Set Current as Default…'),self.set_default_recipe);action(self.recipe_menu,'Restore Default Recipe',self.restore_default_recipe);action(self.recipe_menu,tr('Restore Factory Default'),self.restore_factory_recipe);self.auto_default_action=action(self.recipe_menu,'Auto Load Default Recipe',self.toggle_default_recipe);self.auto_default_action.setCheckable(True);self.auto_default_action.setChecked(True);action(self.recipe_menu,'Default Recipe History…',self.default_recipe_history);group(self.recipe_menu,tr('RECIPE INFORMATION'),('info','history'))
        m=create('Inspection');add_menu_group(m,tr('INSPECTION CONTROL'))
        # Controls and their actions are created later in build().
        group(m,tr('CONFIGURATION'),('roi','inspection'));self.inspection_threshold_action=action(m,tr('Thresholds…'),self.edit_thresholds);self.inspection_reclass_action=action(m,tr('Reclassify'),self.reclassify);add_menu_group(m,tr('DEEP LEARNING EXPERIMENTAL'));action(m,tr('Hybrid Shadow Inspection…'),self.hybrid_shadow_dialog);action(m,tr('Open Hybrid results…'),self.open_hybrid_results);action(m,tr('Inspection History & Manual Review…'),self.inspection_history36);action(m,tr('Daily Hybrid summary…'),self.daily_hybrid_summary);action(m,tr('PatchCore Folder Inspection…'),lambda:self.dl_job_dialog('inspect'));action(m,tr('PatchCore Anomaly Diagnostics…'),lambda:self.dl_job_dialog('diagnose'))
        m=create('Training');group(m,tr('ML DEVELOPMENT'),('train','refit'));group(m,tr('MODEL MANAGEMENT'),('import_model','calibrate'));add_menu_group(m,tr('DEEP LEARNING PREPARATION'));action(m,tr('ROI Patch Preview…'),self.patch_preview_dialog);action(m,tr('Dataset & Patch Management…'),self.patch_dataset_dialog);action(m,tr('Patch Integration Verification…'),self.patch_verify_dialog);add_menu_group(m,tr('DEEP LEARNING EXPERIMENTAL'));action(m,tr('Deep Learning Runtime…'),self.dl_runtime_dialog);action(m,tr('Train PatchCore…'),lambda:self.dl_job_dialog('train'));action(m,tr('DL Model Manager…'),self.dl_model_manager);action(m,tr('Unified DL Model Manager…'),self.model_manager36);action(m,tr('Background / Padding Preview…'),self.bg_preview_dialog);action(m,tr('Train Background Experiment…'),lambda:self.dl_job_dialog('bg_train'));action(m,tr('Automated Experiment Queue…'),self.experiment_queue_dialog)
        m=create('Validation');self.recipe_actions['compare'].setText(tr('Run Validation…'));group(m,tr('EVALUATION'),('compare',));self.test_action=action(m,tr('Independent Testing…'),lambda checked=False:self.validation_dialog(True));m.addAction(self.recipe_actions['validation_resume']);m.addAction(self.recipe_actions['validation_partial']);group(m,tr('ANALYSIS'),('optimizer','validation_history'));add_menu_group(m,tr('DEEP LEARNING EXPERIMENTAL'));action(m,tr('Evaluate PatchCore…'),lambda:self.dl_job_dialog('evaluate'));action(m,tr('PatchCore Scoring Benchmark…'),lambda:self.dl_job_dialog('benchmark'));action(m,tr('Background Scoring Benchmark…'),lambda:self.dl_job_dialog('bg_benchmark'));action(m,tr('Spatial / ROI Scoring Benchmark…'),lambda:self.dl_job_dialog('spatial_benchmark'));action(m,tr('Hybrid Validation Simulation…'),self.hybrid_sim_dialog);action(m,tr('ML / DL Validation Comparison…'),self.comparison34_dialog);action(m,tr('Freeze PatchCore Thresholds…'),lambda:self.dl_job_dialog('calibrate'));action(m,tr('PatchCore Reproducibility / Candidate Freeze…'),self.safety363_dialog)
        m=create('Workspace');add_menu_group(m,'PORTABLE WORKSPACE');action(m,'Workspace & Dataset Manager…',self.portable_workspace_dialog)
        m=create('View');add_menu_group(m,tr('WORKSPACE'));self.workspace_actions={}
        for name in resources.PRESETS:self.workspace_actions[name]=action(m,name+' Layout',lambda checked=False,n=name:self.workspace_preset(n))
        add_menu_group(m,tr('DISPLAY')); self.recipe_panel_menu=m.addMenu(tr('Recipe Panel')); self.recipe_panel_actions={};
        for state,label in (('expanded','Expanded'),('compact','Compact'),('hidden','Hidden')):
            a=self.recipe_panel_menu.addAction(tr(label),lambda checked=False,state=state:self.set_recipe_panel_mode(state));a.setCheckable(True);self.recipe_panel_actions[state]=a
        action(m,tr('Toggle Image Queue'),self.toggle_table);action(m,tr('Toggle Details / Log'),self.toggle_bottom);action(m,tr('Reset Layout'),self.reset_layout)
        bar.addMenu(settings_menu);settings_menu.setTitle(tr('Settings'));self.top_menus['Settings']=settings_menu;old=settings_menu.actions()[0];settings_menu.removeAction(old);add_menu_group(settings_menu,tr('PREFERENCES'));settings_menu.addAction(old);action(settings_menu,tr('Performance…'),self.performance_dialog);action(settings_menu,tr('Hardware & Performance…'),lambda:hardware_ui.Dialog(self).exec());action(settings_menu,tr('Appearance…'),self.appearance_dialog);action(settings_menu,tr('Keyboard Shortcuts…'),self.keyboard_dialog);action(settings_menu,tr('Resource Details…'),self.resource_dialog);action(settings_menu,tr('Notification Center…'),self.notifications_dialog);language_menu=settings_menu.addMenu('Language / 언어');from language_ui import choose;language_menu.addAction('English',lambda:choose(self,'English'));language_menu.addAction('한국어',lambda:choose(self,'한국어'))
        m=create('Help');add_menu_group(m,tr('INFORMATION'));m.addAction(self.recipe_actions['about']);action(m,tr('User Guide…'),self.guide_dialog);add_menu_group(m,tr('TECHNICAL REFERENCE'));action(m,tr('Engineering Knowledge Center…'),lambda:knowledge_ui.Dialog(self).exec());action(m,tr('Model Selection Guide…'),lambda:knowledge_ui.Dialog(self,'Model selection').exec());action(m,tr('Algorithms & Formulas…'),lambda:knowledge_ui.Dialog(self,'XGBoost').exec());action(m,tr('Performance Metrics…'),lambda:knowledge_ui.Dialog(self,'Metrics').exec());action(m,tr('Troubleshooting Guide…'),lambda:knowledge_ui.Dialog(self,'Troubleshooting').exec())
        for m in self.top_menus.values():menu_icons(m)
    def finish_menu_setup(self):
        # Called after the main control buttons are built.
        m=self.top_menus['Inspection'];first=m.actions()[0]
        m.insertAction(m.actions()[1],self.run_selected_action);m.insertAction(m.actions()[2],self.run_all_action);m.insertAction(m.actions()[3],self.resume_action)
        m=self.top_menus['Training'];m.insertAction(m.actions()[1],self.train_pending_action);m.insertAction(m.actions()[2],self.batch_action)
        for m in self.top_menus.values():menu_icons(m)
    def portable_workspace_dialog(self):
        if not self.busy():workspace_ui364.Dialog(self).exec()
    def update_menu_state(self):
        idle=not self.busy()
        if hasattr(self,"engine_selector"):self.engine_selector.setEnabled(idle);self.engine_config.setEnabled(idle)
        for name in ('File','Recipe','Inspection','Training','Validation','Workspace','Settings'):self.top_menus[name].setEnabled(idle)
        self.file_open_action.setEnabled(self.open_btn.isEnabled());self.file_reload_action.setEnabled(self.reload_btn.isEnabled());self.file_output_action.setEnabled(self.output_btn.isEnabled());self.inspection_threshold_action.setEnabled(self.threshold_btn.isEnabled());self.inspection_reclass_action.setEnabled(self.reclass_btn.isEnabled());self.test_action.setEnabled(self.validation_btn.isEnabled())
    def schedule_column_save(self):
        if getattr(self,'resetting_columns',False):return
        if not hasattr(self,'column_timer'):
            self.column_timer=QTimer(self);self.column_timer.setSingleShot(True);self.column_timer.setInterval(600);self.column_timer.timeout.connect(self.save_columns)
        self.column_timer.start()
    def column_preset(self,name):
        self.resetting_columns=True;h=self.table.horizontalHeader()
        try:
            order=list(resources.PRESETS[name]);order+= [c for c in ui.ORDER if c not in order]
            for pos,c in enumerate(order):h.moveSection(h.visualIndex(c),pos)
            for c in range(len(ui.HEADERS)):self.table.setColumnHidden(c,c not in resources.PRESETS[name])
        finally:self.resetting_columns=False
        self.save_columns()
    def workspace_preset(self,name):
        if self.focused:self.focus_view(self.focused)
        if self.right.isHidden():self.toggle_table()
        if self.bottom_split.isHidden():self.toggle_bottom()
        self.column_preset(name);self.main_split.setSizes([1100,500] if name=='Inspection' else [850,750] if name=='Review' else [730,870]);self.left_split.setSizes([650,170] if name=='Inspection' else [560,260]);self.detail_tabs.setCurrentIndex(2 if name=='Development' else 0);self.save_workspace()
    def save_workspace(self):
        self.settings.setValue('workspace_geometry',self.saveGeometry());self.settings.setValue('workspace_main',self.main_split.saveState());self.settings.setValue('workspace_left',self.left_split.saveState());self.settings.setValue('workspace_images',self.image_split.saveState());self.settings.setValue('workspace_queue_hidden',self.right.isHidden());self.settings.setValue('workspace_detail_hidden',self.bottom_split.isHidden());self.settings.setValue('workspace_tab',self.detail_tabs.currentIndex());self.settings.setValue('sync_views',self.sync_views.isChecked())
    def restore_workspace(self):
        for key,obj,fn in [('workspace_geometry',self,'restoreGeometry'),('workspace_main',self.main_split,'restoreState'),('workspace_left',self.left_split,'restoreState'),('workspace_images',self.image_split,'restoreState')]:
            value=self.settings.value(key)
            if value is not None:
                try:getattr(obj,fn)(value)
                except (TypeError,ValueError):pass
        if self.settings.value('workspace_queue_hidden',False,type=bool) and not self.right.isHidden():self.toggle_table()
        if self.settings.value('workspace_detail_hidden',False,type=bool) and not self.bottom_split.isHidden():self.toggle_bottom()
        self.detail_tabs.setCurrentIndex(max(0,min(2,self.settings.value('workspace_tab',0,type=int))))
        self.sync_views.setChecked(self.settings.value('sync_views',True,type=bool));self.apply_appearance()
    def load_profile(self,name):
        return resources.profile_config(name,{k:self.settings.value('performance/'+name+'/'+k,v) for k,v in resources.PROFILES[name].items()})
    def apply_profile(self):
        cfg=self.performance_config=self.load_profile(self.profile);self.table._timer.setInterval(cfg['refresh']);self.log.set_buffer_limit(cfg['log']);self.log.timer.setInterval(cfg['refresh']);self.preview_cache.resize(cfg['cache']*1024**2);QPixmapCache.setCacheLimit(min(32768,cfg['cache']*1024//8));self.resource_timer.start(cfg['monitor']);self.poll_resources();self.settings.setValue('performance_profile',self.profile)
    def performance_dialog(self):
        if self.busy():return
        d=QDialog(self);d.setWindowTitle('Performance Settings');l=QVBoxLayout(d);f=QFormLayout();l.addLayout(f);combo=QComboBox();combo.addItems(list(resources.PROFILES));combo.setCurrentText(self.profile);f.addRow('Profile',combo);spins={}
        labels={'refresh':'GUI refresh interval (ms)','log':'Live log lines','cache':'Overlay cache (MiB)','monitor':'Resource poll interval (ms)','workers':'Fresh inspection / validation worker cap'}
        for k,(lo,hi) in resources.RANGES.items():
            b=QSpinBox();b.setRange(lo,hi);b.setSingleStep(250 if k in ('refresh','log') else 32 if k=='cache' else 5000 if k=='monitor' else 1);spins[k]=b;f.addRow(labels[k],b)
        def refresh(*_):
            for k,v in self.load_profile(combo.currentText()).items():spins[k].setValue(v)
        combo.currentTextChanged.connect(refresh);refresh();reset=QPushButton('Restore profile defaults');reset.clicked.connect(lambda:[spins[k].setValue(v) for k,v in resources.PROFILES[combo.currentText()].items()]);l.addWidget(reset)
        summary=QLabel('Recipe worker setting is preserved. Recovery uses recorded settings. Training uses the Recipe workers (1–4). Cache limit is not an overall process RAM limit.');summary.setWordWrap(True);l.addWidget(summary);b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);b.accepted.connect(d.accept);b.rejected.connect(d.reject);l.addWidget(b)
        if d.exec():
            self.profile=combo.currentText()
            for k,b in spins.items():self.settings.setValue('performance/'+self.profile+'/'+k,b.value())
            self.apply_profile()
    def apply_appearance(self):
        app=QApplication.instance();size=max(10,min(16,self.settings.value('ui_font',12,type=int)))
        theme.apply(app,self.settings.value('ui_theme','Dark'),size,STYLE)
        if hasattr(self,'category_summary'):self.update_category_summary()
        if hasattr(self,'log'):self.log.rebuild()
        if hasattr(self,'details') and self.details.info:self.details.display(self.details.info,self.details.last_score)
        if hasattr(self,'table'):self.table.viewport().update();self.table.frozen.viewport().update()
    def hybrid_sim_dialog(self):
        if not self.busy():
            import hybrid_sim_ui
            hybrid_sim_ui.Dialog(self).exec()
    def comparison34_dialog(self):
        if not self.busy():
            from comparison_ui import Dialog
            Dialog(self).exec()
    def experiment_queue_dialog(self):
        if not self.busy():
            import experiment_ui
            experiment_ui.Dialog(self).exec()
    def daily_hybrid_summary(self):
        if self.busy():return
        from daily_shadow import summarize
        try:
            root=Path(self.paths.get('exports'));report=summarize(root)
            d=QDialog(self);d.setWindowTitle(tr('Daily Hybrid summary…'));d.resize(760,580);l=QVBoxLayout(d);v=QPlainTextEdit(json.dumps(report,indent=2,ensure_ascii=False));v.setReadOnly(True);l.addWidget(v);b=QPushButton(tr('Close'));b.clicked.connect(d.accept);l.addWidget(b);d.exec()
        except Exception as exc:QMessageBox.warning(self,tr('Inspection results'),str(exc))
    def open_hybrid_results(self):
        if self.busy():return
        folder=QFileDialog.getExistingDirectory(self,tr('Open Hybrid results…'),self.paths.get('exports'))
        if folder:
            try:
                from unified_results import Results
                Results(self,folder).exec()
            except Exception as exc:QMessageBox.warning(self,tr('Inspection results'),str(exc))
    def hybrid_shadow_dialog(self,mode=None):
        if not self.busy():
            import hybrid_ui
            hybrid_ui.Dialog(self,mode=mode if isinstance(mode,str) else None).exec()
    def dl_job_dialog(self,mode):
        if not self.busy():dl_jobs_ui.Dialog(self,mode).exec()
    def bg_preview_dialog(self):
        if not self.busy():
            import bg_preview_ui
            bg_preview_ui.Dialog(self,self.current_roi()).exec()
    def model_manager36(self):
        if not self.busy():
            from infrastructure_ui36 import Manager
            Manager(self).exec()
    def inspection_history36(self):
        if not self.busy():
            from infrastructure_ui36 import History
            History(self).exec()
    def dl_model_manager(self):
        if not self.busy():dl_jobs_ui.Manager(self).exec()
    def dl_runtime_dialog(self):
        if not self.busy():dl_runtime_ui.Dialog(self).exec()
    def patch_verify_dialog(self):
        if not self.busy():patch_verify_ui.Dialog(self).exec()
    def patch_dataset_dialog(self):
        if not self.busy():patch_dataset_ui.Dialog(self,self.current_roi()).exec()
    def set_default_recipe(self):
        if self.busy():return
        if not self.recipe_path or not self.model or self.is_recipe_dirty():QMessageBox.warning(self,'Default Recipe','Open a trained saved recipe (Save As if modified) first.');return
        if QMessageBox.question(self,'Set Default Recipe','Protect a local copy of this saved recipe and automatically load it at startup? Previous defaults are retained.')!=QMessageBox.StandardButton.Yes:return
        try:
            p,d=default_recipe.register(self.recipe_path);self.activate_recipe(p,d);self.auto_default_action.setChecked(True)
        except Exception as e:QMessageBox.warning(self,'Default Recipe',str(e))
    def restore_default_recipe(self):
        if self.busy() or not self.confirm_discard():return
        try:self.activate_recipe(*(default_recipe.load() if default_recipe.state()['active'] else default_recipe.factory()))
        except Exception as e:QMessageBox.warning(self,'Default Recipe',str(e))
    def restore_factory_recipe(self):
        if self.busy() or not self.confirm_discard():return
        try:self.activate_recipe(*default_recipe.restore_factory());self.auto_default_action.setChecked(True);self.engine_selector.setCurrentIndex(self.engine_selector.findData('ML Only'))
        except Exception as e:QMessageBox.warning(self,'Factory Default',str(e))
    def toggle_default_recipe(self,checked):
        try:default_recipe.autoload(checked)
        except Exception as e:QMessageBox.warning(self,'Default Recipe',str(e))
    def default_recipe_history(self):
        if self.busy():return
        try:
            entries=list(reversed(default_recipe.state()['history']))
            if not entries:QMessageBox.information(self,'Default Recipe','No default history yet.');return
            d=QDialog(self);d.setWindowTitle('Default Recipe History');l=QVBoxLayout(d);combo=QComboBox();l.addWidget(combo)
            for e in entries:combo.addItem(f"{e['name']} · r{e['revision']} · {e['time']}",e['key'])
            b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);b.accepted.connect(d.accept);b.rejected.connect(d.reject);l.addWidget(b)
            if d.exec() and self.confirm_discard():self.activate_recipe(*default_recipe.select(combo.currentData()));self.auto_default_action.setChecked(True)
        except Exception as e:QMessageBox.warning(self,'Default Recipe',str(e))
    def safety363_dialog(self):
        if not self.busy():
            from safety_ui363 import Dialog
            Dialog(self).exec()
    def startup_default_recipe(self):
        try:
            state=default_recipe.state();self.auto_default_action.setChecked(state['autoload'])
            if state['autoload']:
                self.activate_recipe(*default_recipe.startup());self.engine_selector.setCurrentIndex(self.engine_selector.findData('ML Only'))
        except Exception as e:
            self.model=None;self.phase_state=None;self.recipe_doc=None;self.recipe_path=None;self.refresh_model();self.update_controls();QMessageBox.warning(self,'Default Recipe failed','Automatic loading failed; inspection disabled until a valid recipe is opened.\n'+str(e))
    def patch_preview_dialog(self):
        names=self.selected()
        initial=self.files.get(names[0]) if names else None
        patch_preview.show_dialog(self,initial,self.current_roi(),self.mode.currentText())
    def appearance_dialog(self):
        d=QDialog(self);d.setWindowTitle('Appearance');l=QFormLayout(d);theme=QComboBox();theme.addItems(['Dark','Light']);theme.setCurrentText(self.settings.value('ui_theme','Dark'));font=QComboBox();font.addItems([str(x) for x in range(10,17)]);font.setCurrentText(str(self.settings.value('ui_font',12,type=int)));l.addRow('Theme',theme);l.addRow('Base font (px)',font);b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);b.accepted.connect(d.accept);b.rejected.connect(d.reject);l.addRow(b)
        if d.exec():self.settings.setValue('ui_theme',theme.currentText());self.settings.setValue('ui_font',int(font.currentText()));self.apply_appearance()
    def poll_resources(self):
        try:
            import psutil
            if not hasattr(self,'_process'):self._process=psutil.Process();psutil.cpu_percent(None)
            cpu=psutil.cpu_percent(None);ram=psutil.virtual_memory();rss=self._process.memory_info().rss;self._peak_ram=max(self._peak_ram,rss);self._resource_values=(cpu,ram.percent,rss,ram.available)
            text=f'CPU {cpu:.0f}% | RAM {ram.percent:.0f}% | App {rss/1024**2:.0f} MB'
        except Exception:text='CPU / RAM unavailable';self._resource_values=None
        now=time.monotonic()
        if now-self._last_disk>=30 or not self._disk_text:
            self._last_disk=now
            try:
                usage=resources.disk_free(self.output or self.paths.get('reports'));self._disk_text=f'Disk free {usage.free/1024**3:.1f} GiB'+(' LOW' if usage.free<20*1024**3 else '')
            except OSError:self._disk_text='Disk unavailable'
        self.resource_label.setText(text+' | '+self._disk_text);theme.local(self.resource_label,'color:#e5bc76' if (self._resource_values and self._resource_values[1]>=85) or 'LOW' in self._disk_text else '');self.resource_label.setToolTip(f'{self.profile} · Peak sampled app RSS: {self._peak_ram/1024**2:.0f} MB · Overlay cache {self.preview_cache.used/1024**2:.1f} MB. Values are sampled, not continuous peak measurements.')
    def resource_dialog(self):
        self.poll_resources();QMessageBox.information(self,'Resource Details',self.resource_label.text()+'\n'+self.resource_label.toolTip()+'\nDisk: selected output volume (or reports folder). Workers are configured in the Recipe; fresh runtime cap in Performance Settings. Report-only planning estimate: 16 KiB per queued image, excluding image exports.')
    def notifications_dialog(self):
        d=QDialog(self);d.setWindowTitle('Notification Center');d.resize(800,420);l=QVBoxLayout(d);t=QPlainTextEdit();t.setReadOnly(True);t.setPlainText('\n'.join(' | '.join(e) for e in self.log.notices) or 'No recent warnings / errors.');l.addWidget(t);b=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);b.rejected.connect(d.reject);l.addWidget(b);d.exec()
    def keyboard_dialog(self):QMessageBox.information(self,'Keyboard Shortcuts','Ctrl+O: Open folder\nCtrl+Enter: Inspection menu\nCtrl+T: Toggle queue\nCtrl+D: Toggle details\nAlt+Up / Down: Previous / next visible image\nCtrl+Shift+O / N: Mark selected OK / NG\nCtrl+Shift+C: Copy selected Cell IDs')
    def guide_dialog(self):knowledge_ui.Dialog(self,'User Manual').exec()
    def copy_selected_ids(self):QApplication.clipboard().setText('\n'.join(dict.fromkeys(self._metadata.get(n,{}).get('cell_id',n) for n in self.selected())))
    def navigate(self,step):
        if not self.rows:return
        cur=self.table.currentRow();start=cur+step if cur>=0 else (0 if step>0 else self.table.rowCount()-1)
        for i in range(start,self.table.rowCount() if step>0 else -1,step):
            if not self.table.isRowHidden(i):self.table.selectRow(i);self.table.setCurrentIndex(self.table.model().index(i,0));self.table.scrollTo(self.table.model().index(i,0));return
    def current_identity(self):
        # Recompute expensive model/phase identity only when the object is replaced.
        st=self.phase_state;cached=getattr(self,'_identity_phase',None)
        if cached is not st or not hasattr(self,'_identity_phase_value'):
            self._identity_phase=st;cfg=dict((st or {}).get('settings',{}));cfg.pop('workers',None);self._identity_phase_value=recipe.digest({'settings':cfg,'model':(st or {}).get('model')})
        return (self.model_fingerprint(),self._identity_phase_value,recipe.digest(self.current_roi()),self.mode.currentText(),self.low,self.high)
    def results_stale(self,ignore_global=False):
        if not self.records:return False
        if self._result_identity is None or self._mixed_results:return True
        cur=self.current_identity();old=self._result_identity;return old[:4]!=cur[:4] if ignore_global else old!=cur
    def update_stale_warning(self):
        stale=self.results_stale();self.stale_label.setVisible(stale);self.stale_label.setText(('THRESHOLDS CHANGED · Reclassify or rerun.' if not self.results_stale(ignore_global=True) else 'STALE / MIXED RESULTS · Rerun inspection for current Recipe.') if stale else '')
    def detail_tab_changed(self,index):
        if not hasattr(self,'detail_tabs'):return
        self.log.set_render_active(index==1 and not self.bottom_split.isHidden()) if hasattr(self,'log') else None
        if self.shown:self.show_image(self.shown)
    def request_preview(self,n,r,flags,key):
        path=self.files[n]
        # Cache key includes stat and the recorded SHA; the renderer verifies source bytes on cache miss.
        try:st=path.stat();cache_key=(str(path),st.st_size,st.st_mtime_ns,r.get('source_sha256'),id(r),flags,self.opacity.value())
        except OSError as exc:self.views[1].view.set_file(None,str(exc));return
        image=self.preview_cache.get(cache_key)
        self.preview_pending=(key,cache_key,path,r,self.geometry.get(n),flags,self.opacity.value(),image)
        if self.preview_worker is None:self.start_preview()
    def start_preview(self):
        if not self.preview_pending:return
        key,cache_key,path,r,g,flags,opacity,image=self.preview_pending;self.preview_pending=None
        w=PreviewWorker((key,cache_key),path,r,g,flags,opacity,self,cached=image);self.preview_worker=w
        w.ready.connect(self.preview_ready,Qt.ConnectionType.QueuedConnection);w.finished.connect(self.preview_finished,Qt.ConnectionType.QueuedConnection);w.start()
    @Slot(object,object,str)
    def preview_ready(self,identity,img,error):
        key,cache_key=identity
        if key!=self.preview_key or self.views[1].isHidden():return
        try:
            st=Path(cache_key[0]).stat()
            if (st.st_size,st.st_mtime_ns)!=(cache_key[1],cache_key[2]):raise OSError('Source changed during preview; rerun inspection.')
        except OSError as exc:self.views[1].view.set_file(None,str(exc));return
        if img is None:self.views[1].view.set_file(None,error);return
        self.preview_cache.put(cache_key,img,img.sizeInBytes());self.set_overlay_image(img)
    @Slot()
    def preview_finished(self):
        w=self.preview_worker;self.preview_worker=None
        if w:w.deleteLater()
        self.start_preview()
    def set_overlay_image(self,img):
        self._syncing=True
        try:self.views[1].view.set_image(img)
        finally:self._syncing=False
        self.sync_view(self.views[0].view)
    def sync_view(self,source):
        if self._syncing or not self.sync_views.isChecked() or source.pix is None:return
        other=self.views[1].view if source is self.views[0].view else self.views[0].view
        if other.pix is None or any(v.isHidden() for v in self.views) or source.sceneRect().size()!=other.sceneRect().size():return
        self._syncing=True
        try:
            center=source.mapToScene(source.viewport().rect().center());other.fitted=source.fitted
            if source.fitted:other.fit_image()
            else:other.setTransform(source.transform());other.centerOn(center);other.zoomChanged.emit(other.transform().m11())
        finally:self._syncing=False
    def jump_response(self):
        if not self.shown:return
        geom=self.geometry.get(self.shown) or {};boxes=geom.get('advanced_boxes') or geom.get('suspects') or []
        if not boxes:QMessageBox.information(self,'ROI navigation','No recorded response box.');return
        # Navigate recorded response boxes, not an inferred defect location.
        i=getattr(self,'_jump_index',-1)+1;self._jump_index=i%len(boxes);x,y,w,h=boxes[self._jump_index]['bbox'];from PySide6.QtCore import QRectF
        view=self.views[0].view
        if view.pix is not None:
            view.fitted=False;view.fitInView(QRectF(x-max(20,w),y-max(20,h),w+2*max(20,w),h+2*max(20,h)),Qt.AspectRatioMode.KeepAspectRatio);view.zoomChanged.emit(view.transform().m11());self.sync_view(view)
    def compare_pair(self):
        if not self.shown:return
        m=self._metadata.get(self.shown,{});cid=m.get('cell_id');matches=[n for n,v in self._metadata.items() if cid and v.get('cell_id','').casefold()==cid.casefold()]
        if not matches:QMessageBox.information(self,'Compare TOP / BOTTOM','No parsed Cell ID.');return
        groups={v:[n for n in matches if self._metadata[n].get('filename_orientation')==v] for v in ('TOP','BOTTOM')}
        d=QDialog(self);d.setWindowTitle('Compare TOP / BOTTOM · '+cid);d.resize(1000,700);l=QVBoxLayout(d);l.addWidget(QLabel('Filename orientation; multiple images require explicit selection.'));row=QHBoxLayout();l.addLayout(row)
        for view,names in groups.items():
            col=QVBoxLayout();row.addLayout(col,1);col.addWidget(panel_heading(view));selector=QComboBox();selector.addItems(names or ['No image']);col.addWidget(selector);v=ImageView();col.addWidget(v,1);selector.currentTextChanged.connect(lambda n,v=v:v.set_file(self.files.get(n)));v.set_file(self.files.get(names[0]) if names else None)
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);b.rejected.connect(d.reject);l.addWidget(b);d.exec()
    def setup_columns(self):
        self.column_settings=QSettings('ReworkVision','TableLayout362'); h=self.table.horizontalHeader()
        h.setSectionsMovable(True); h.setFirstSectionMovable(False); h.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu); h.customContextMenuRequested.connect(self.column_menu)
        self.reset_columns(False)
        state=self.column_settings.value('header')
        if state is not None:h.restoreState(state)
        else:self.column_preset('Inspection')
        h.moveSection(h.visualIndex(0),0)
        try:
            col=int(self.column_settings.value('sort_column',-1)); self.sort_col=col if 0<=col<len(ui.HEADERS) else None
            self.sort_order=Qt.SortOrder(int(self.column_settings.value('sort_order',0)))
        except (ValueError,TypeError):self.sort_col=None; self.sort_order=Qt.SortOrder.AscendingOrder
        if self.table.isColumnHidden(0):self.table.showColumn(0)
        if self.sort_col is not None:h.setSortIndicator(self.sort_col,self.sort_order); h.setSortIndicatorShown(True)
        h.sectionMoved.connect(lambda *_:self.schedule_column_save()); h.sectionResized.connect(lambda *_:self.schedule_column_save())
    def save_columns(self):
        if getattr(self,'resetting_columns',False):return
        self.column_settings.setValue('header',self.table.horizontalHeader().saveState()); self.column_settings.setValue('sort_column',-1 if self.sort_col is None else self.sort_col); self.column_settings.setValue('sort_order',self.sort_order.value)
    def reset_columns(self,save=True):
        self.resetting_columns=True; h=self.table.horizontalHeader()
        try:
            for visual,logical in enumerate(ui.ORDER):h.moveSection(h.visualIndex(logical),visual)
            for i,w in enumerate(ui.WIDTHS):
                self.table.showColumn(i); self.table.setColumnWidth(i,w); self.table.setColumnHidden(i,i in ui.HIDDEN)
            self.sort_col=None; self.sort_order=Qt.SortOrder.AscendingOrder; h.setSortIndicatorShown(False)
        finally:self.resetting_columns=False
        if save:self.save_columns()
    def column_menu(self,pos):
        h=self.table.horizontalHeader(); menu=QMenu(self)
        add_menu_group(menu,'COLUMN PRESETS')
        for name in resources.PRESETS:menu.addAction(name,lambda checked=False,n=name:self.column_preset(n))
        add_menu_group(menu,'VISIBLE COLUMNS')
        for i in ui.ORDER:
            action=menu.addAction(tr(self.table.store.headers[i])); action.setCheckable(True); action.setChecked(not self.table.isColumnHidden(i)); action.setEnabled(i!=0)
            action.toggled.connect(lambda checked,col=i:self.toggle_column(col,checked))
        menu.addSeparator(); menu.addAction('Reset Column Layout',lambda:self.reset_columns())
        menu_icons(menu); menu.exec(h.mapToGlobal(pos))
    def toggle_column(self,col,visible):
        self.table.setColumnHidden(col,not visible); self.save_columns()
    def fill_scores(self,n,r):
        if n not in self.rows:return
        index=self.rows[n];_,values,numbers=self.table.store.rows[index]
        for col,v in ui.scores(r).items():
            values[col]='—' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v)
            if col in ui.SCORE_COLUMNS:
                if v is None:numbers.pop(col,None)
                else:numbers[col]=v
        self.table.dirty(index)
    def busy(self):return self.worker is not None
    def say(self,text):self.statusBar().showMessage(text); self.log.appendPlainText(text)
    def model_fingerprint(self):
        if getattr(self,'_fingerprint_model',None) is not self.model or not hasattr(self,'_fingerprint_value'):
            self._fingerprint_model=self.model;self._fingerprint_value=recipe.digest(self.model)
        return self._fingerprint_value
    def advanced_ready(self):
        st=self.phase_state or {};m=st.get('model');c=st.get('settings',{})
        return bool(m and m.get('legacy_hash')==self.model_fingerprint() and m.get('direction')==self.mode.currentText() and m.get('type')==c.get('model_type') and m.get('tools')==c.get('tools') and m.get('use_intensity')==c.get('use_intensity'))
    def is_recipe_dirty(self):
        if self.recipe_doc is None:return False
        d=self.recipe_doc; settings=dict(low=self.low,high=self.high,mode=self.mode.currentText(),**(self.current_roi() if d['schema']==2 or 'active_rois' in d['settings'] else {}))
        return settings!=d['settings'] or self.phase_state!=d.get('phase2') or self.model!=d.get('model')
    def refresh_score_header(self):
        if not hasattr(self,'table'):return
        active=(self.phase_state or {}).get('settings',{}).get('model_type')
        run=(((getattr(self,'run_recipe',None) or {}).get('phase2') or {}).get('model') or {}).get('type')
        self.table.store.set_advanced_header(ui.advanced_header(active,run,bool(self.records),bool(self.records) and getattr(self,'_mixed_results',False)))
    def set_recipe_panel_mode(self,mode,refresh=True):
        # Presentation only: never mutate recipe, thresholds or inspection identity.
        if mode not in ('expanded','compact','hidden'):mode='compact'
        self.recipe_panel_mode=mode
        expanded=mode=='expanded'; hidden=mode=='hidden'
        self.dashboard_body.setVisible(expanded);self.recipe_limits_body.setVisible(expanded)
        self.recipe_inline_limits.setVisible(mode=='compact')
        self.dashboard_hide.setVisible(not hidden)
        self.dashboard_hide.setToolTip(tr('Hide Recipe Panel'))
        with QSignalBlocker(self.dashboard_toggle):
            self.dashboard_toggle.setCheckable(not hidden);self.dashboard_toggle.setChecked(not expanded and not hidden)
        self.dashboard_toggle.setText(tr('Show Recipe' if hidden else 'Collapse' if expanded else 'Expand'))
        # Hidden toggle is a regular push button; restore compact via clicked handler.
        self.recipe_dashboard.layout().setContentsMargins(8,5 if expanded else 2,8,5 if expanded else 2)
        self.recipe_dashboard.layout().setSpacing(4 if expanded else 0)
        self.model_label.setWordWrap(expanded)
        self.model_label.setSizePolicy(QSizePolicy.Policy.Ignored if not expanded else QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Preferred)
        theme.local(self.model_label,'font-size:'+('16' if expanded else '12')+'px;font-weight:700;color:#eef5fc')
        for state,a in self.recipe_panel_actions.items():
            with QSignalBlocker(a):a.setChecked(state==mode)
        self.settings.setValue('recipe_panel_mode',mode)
        self.settings.setValue('dashboard_collapsed',not expanded)
        if refresh:self.refresh_recipe_header()
    def refresh_recipe_header(self):
        if not hasattr(self,'_recipe_header'):return
        name,mode,model,protected=self._recipe_header
        full=tr('ACTIVE RECIPE')+' · '+name+' | '+mode+' / '+model
        if protected:full+=' · '+tr('PROTECTED DEFAULT SNAPSHOT')
        state=self.recipe_panel_mode
        text=full if state=='expanded' else name+' · '+model if state=='compact' else name
        if protected and state!='expanded':text+=' · '+tr('Protected')
        self.model_label.setText(text);self.model_label.setToolTip(full+'\n'+str(self.recipe_path or name))
    def refresh_model(self):
        self.refresh_score_header()
        c=advanced.settings({'phase2':self.phase_state} if self.phase_state else None); c={**c,'mode':'legacy'} if self.phase_state is None else c; active=self.advanced_ready(); doc=self.recipe_doc; name=doc['name'] if doc else 'No Recipe Loaded'; dirty=self.is_recipe_dirty()
        mode=dash.MODES[c['mode']]; model=dash.NAMES[c['model_type']] if c['mode'] in ('advanced_only','ensemble','hybrid') else 'Legacy LR'
        if c['mode']=='shadow':model+=' (Shadow: '+dash.NAMES[c['model_type']]+')'
        if c['mode'] in ('advanced_only','ensemble','hybrid') and not active:model+=' · Unavailable'
        status='No Recipe Loaded' if not doc else 'Training Required' if c['mode'] in ('advanced_only','ensemble','hybrid') and not active else 'Unsaved Changes' if dirty else 'Saved'
        if dirty and status=='Training Required':status+=' · Unsaved'
        color='#f0a09c' if 'Training Required' in status else '#e1c07b' if dirty else '#91d3ac' if doc else '#a4c2d8'
        self.recipe_status.setText(tr(status)); theme.local(self.recipe_status,'font-weight:700;color:'+color)
        self._recipe_header=(name,mode,model,default_recipe.protected(self.recipe_path))
        self.refresh_recipe_header()
        samples=(self.model or {}).get('samples',{}); ng=sum(x['y'] for x in samples.values()); values=dict(mode=mode,model=model,version=f"r{doc['revision'] if doc else '—'} / v{(self.model or {}).get('version','—')}",ok=f'{len(samples)-ng:,}',ng=f'{ng:,}',roi=roi.description(self.current_roi()))
        for key,value in values.items():self.dashboard_values[key].setText(value)
        if hasattr(self,'threshold_label'):self.update_threshold_label()
        if hasattr(self,'stale_label'):self.update_stale_warning()
    def update_category_summary(self):
        from collections import Counter
        tally=Counter(r.get("category") for r in self.records.values()); counts=[tally[c] for c in CATEGORIES]; self.category_summary.setText(theme.translate(f'Total: {len(self.files):,} &nbsp; | &nbsp; Pending: {max(0,len(self.files)-len(self.records)):,} &nbsp; | &nbsp; '+ ' &nbsp; | &nbsp; '.join(f'<span style="color:{color}">{label}: <b>{n:,}</b></span>' for label,n,color in zip(('OK','Review','High NG'),counts,('#91d3ac','#e1c07b','#f0a09c')))))
    def current_roi(self):
        return roi.settings_config(self.recipe_doc['settings']) if self.recipe_doc else roi.model_config(self.model)
    def snapshot(self):
        doc=deepcopy(self.recipe_doc) if self.recipe_doc else recipe.make('Legacy model',self.model,self.low,self.high,self.mode.currentText())
        doc['model']=deepcopy(self.model); doc['settings']=dict(low=self.low,high=self.high,mode=self.mode.currentText(),**(self.current_roi() if doc['schema']==2 or 'active_rois' in doc['settings'] else {}));
        if self.phase_state is not None:doc['schema']=3;doc['phase2']=deepcopy(self.phase_state)
        return doc
    def recipe_dirty(self,*args):
        if hasattr(self,'threshold_label'):self.refresh_model()
    def confirm_discard(self):
        if not self.is_recipe_dirty():return True
        ans=QMessageBox.question(self,'Unsaved Recipe','Save changed recipe settings?',QMessageBox.StandardButton.Save|QMessageBox.StandardButton.Discard|QMessageBox.StandardButton.Cancel)
        return self.save_recipe() if ans==QMessageBox.StandardButton.Save else ans==QMessageBox.StandardButton.Discard
    def default_paths_dialog(self):
        if self.busy():return
        old=self.paths.get('results');self.paths.dialog(self)
        if self.paths.get('results')!=old:
            self.output=Path(self.paths.get('results'));self.update_paths();self.update_controls()
    def remember_recipe(self,path):
        recent=self.settings.value('recent_recipes',[],type=list);p=str(Path(path).resolve());self.settings.setValue('recent_recipes',[p]+[x for x in recent if x!=p][:9])
    def refresh_recent_recipes(self):
        self.recent_menu.clear()
        for p in self.settings.value('recent_recipes',[],type=list):
            a=self.recent_menu.addAction(Path(p).name,lambda checked=False,p=p:self.open_recent(p));a.setToolTip(p);a.setEnabled(Path(p).is_file())
    def open_recent(self,p):
        if self.busy() or not self.confirm_discard():return
        try:self.activate_recipe(p,recipe.load(p))
        except Exception as e:QMessageBox.warning(self,'Recipe',str(e))
    def select_pair(self,stage):
        d=QDialog(self);d.setWindowTitle(stage.title()+' folders');v=QVBoxLayout(d);f=QFormLayout();v.addLayout(f);ed={}
        for n in ('ok','ng'):
            key=stage+'_'+n;e=QLineEdit(self.paths.get(key));ed[n]=e;r=QHBoxLayout();r.addWidget(e);b=QPushButton(tr('Browse…'));r.addWidget(b);f.addRow(n.upper(),r)
            def browse(_,e=e,key=key):
                p=self.paths.browse(d,key,'Choose folder',e.text())
                if p:e.setText(p)
            b.clicked.connect(browse)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);v.addWidget(buttons);buttons.accepted.connect(d.accept);buttons.rejected.connect(d.reject)
        if not d.exec():return '', ''
        a,b=(ed[n].text().strip() for n in ('ok','ng'))
        if not a or not b or not Path(a).is_dir() or not Path(b).is_dir():QMessageBox.warning(self,'Folders','Select existing folders.');return '', ''
        return a,b
    def recipe_target(self):
        p,_=QFileDialog.getSaveFileName(self,'Save Recipe',self.paths.save_start('recipe', (self.recipe_path.stem+'_copy.vision') if self.recipe_path else 'New_Recipe.vision'),'Vision Recipe (*.vision)')
        if not p:return None
        p=Path(p)
        if p.suffix.lower()!='.vision':p=p.with_suffix('.vision')
        if p.exists():QMessageBox.warning(self,'Recipe','Choose a new filename; existing recipes are not overwritten.'); return None
        self.paths.offer(self,'recipe',p.parent);return p
    def activate_recipe(self,path,doc):
        self.recipe_path=Path(path); self.recipe_doc=doc; self.phase_state=deepcopy(doc.get('phase2')); self.model=deepcopy(doc['model']); s=doc['settings']; self.low,self.high=s['low'],s['high']; self.mode.setCurrentText(s['mode']); self.update_threshold_label(); self.refresh_model()
        if self.source:self.reload(cancelable=False)
        self.completed=False; self.records.clear(); self.record_outputs.clear(); self.geometry.clear(); self.preview_key=None; self.last_export=None; self.run_recipe=None; self.update_controls(); self.say('Recipe loaded: '+str(path)); self.remember_recipe(path)
        if any(doc['engine'].get(k)!=recipe.engine().get(k) for k in ('opencv','numpy')):QMessageBox.warning(self,'Runtime mismatch','OpenCV/NumPy version differs; exact scores are not guaranteed.')
    def advanced_dialog(self):
        if self.busy():return
        c=advanced.settings({'phase2':self.phase_state} if self.phase_state else None);dialog=QDialog(self);dialog.setWindowTitle('Inspection Settings · experimental');layout=QVBoxLayout(dialog);layout.addWidget(panel_heading('INSPECTION SETTINGS'));scroll=QScrollArea();scroll.setWidgetResizable(True);body=QWidget();form=QFormLayout(body);scroll.setWidget(body);layout.addWidget(scroll,1);dialog.resize(580,590)
        mode=QComboBox()
        for key,label in [('legacy','Legacy LR'),('shadow','Shadow — compare only'),('hybrid','Hybrid — conservative rules'),('advanced_only','Advanced ML Only — experimental'),('ensemble','Ensemble — conservative ML agreement')]:mode.addItem(label,key)
        mode.setCurrentIndex(mode.findData(c['mode']));form.addRow('Decision mode',mode)
        intensity=QCheckBox('Intensity / Blackhat ML features');intensity.setChecked(c['use_intensity']);form.addRow(panel_heading('INSPECTION TOOLS'));form.addRow(intensity)
        boxes={}
        for k in advanced.TOOLS:
            b=QCheckBox(k.title());b.setChecked(k in c['tools']);boxes[k]=b;form.addRow(b)
        form.addRow(panel_heading('GEOMETRY LIMITS'));spins={}
        for k in ('edge_limit','blob_limit','curvature_limit','rule_high','min_support'):
            b=QDoubleSpinBox();b.setDecimals(6);b.setRange(.000001,1);b.setSingleStep(.001);b.setValue(c[k]);spins[k]=b;form.addRow(k.replace('_',' ').title(),b)
        form.addRow(panel_heading('MODEL & PERFORMANCE'));workers=QComboBox();workers.addItems(['1','2','3','4']);workers.setCurrentText(str(c['workers']));form.addRow('CPU workers',workers)
        kind=QComboBox();names={'lr':'Logistic Regression (LR)','rf':'Random Forest (RF)','xgb':'XGBoost (XGB)'}
        descriptions={'lr':'Fast, interpretable linear baseline; suitable for simple feature relationships.','rf':'Multiple decision trees; suitable for varied nonlinear separator damage patterns.','xgb':'Boosted decision trees; suitable for complex feature relationships and difficult classification.'}
        for k,n in names.items():kind.addItem(n,k)
        kind.setCurrentIndex(kind.findData(c['model_type']));form.addRow('Advanced ML model',kind)
        model_info=QLabel();model_info.setWordWrap(True);form.addRow(model_info)
        saved=(self.phase_state or {}).get('model');thresholds=deepcopy(c.get('model_thresholds',{}));threshold_widgets={}
        form.addRow(panel_heading('MODEL-SPECIFIC THRESHOLDS'))
        for k,n in names.items():
            custom=QCheckBox('Custom');custom.setChecked(k in thresholds);lo=QDoubleSpinBox();hi=QDoubleSpinBox()
            for b,v in zip((lo,hi),thresholds.get(k,(self.low,self.high))):b.setDecimals(4);b.setRange(0,1);b.setSingleStep(.01);b.setValue(v);b.setEnabled(custom.isChecked());custom.toggled.connect(b.setEnabled)
            line=QHBoxLayout();line.addWidget(custom);line.addWidget(QLabel(tr('Normal')));line.addWidget(lo);line.addWidget(QLabel(tr('High NG')));line.addWidget(hi);form.addRow(n,line);threshold_widgets[k]=(custom,lo,hi)
        def refresh_model_info(*_):
            k=kind.currentData();saved=advanced.model_bank(self.phase_state).get(k) or (self.phase_state or {}).get('model');compatible=bool(saved and saved.get('legacy_hash')==self.model_fingerprint() and saved.get('direction')==self.mode.currentText() and saved.get('tools')==[n for n,b in boxes.items() if b.isChecked()] and saved.get('use_intensity')==intensity.isChecked())
            if compatible and saved['type']==k:
                samples=list(saved['samples'].values());ng=sum(x['y'] for x in samples);status=f'Trained · OK {len(samples)-ng} / NG {ng} · {saved.get("trained_at","date not recorded")} · ID {advanced.fingerprint(saved)[:12]}'
            elif compatible:status='Not fitted in this recipe · cached features available for explicit refit'
            else:status='Not trained / stale · folder training required'
            model_info.setText(descriptions[k]+'\n'+status)
        kind.currentIndexChanged.connect(refresh_model_info);intensity.toggled.connect(refresh_model_info)
        for b in boxes.values():b.toggled.connect(refresh_model_info)
        refresh_model_info()
        note=QLabel('Shadow keeps Legacy LR. Advanced Only uses the selected model with quality gates. Ensemble requires both ML models to agree on OK; geometry is diagnostic. Hybrid retains legacy and geometry safeguards. All new modes are experimental. Custom thresholds override global ML limits for that model; unchecked uses global limits. Geometry limits are independent. Changing model selection does not train it.');note.setWordWrap(True);layout.addWidget(note)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);layout.addWidget(buttons)
        if not dialog.exec():return
        thresholds={k:[lo.value(),hi.value()] for k,(custom,lo,hi) in threshold_widgets.items() if custom.isChecked()}
        c.update(mode=mode.currentData(),use_intensity=intensity.isChecked(),tools=[k for k,b in boxes.items() if b.isChecked()],workers=int(workers.currentText()),model_type=kind.currentData(),model_thresholds=thresholds,**{k:b.value() for k,b in spins.items()})
        m=(self.phase_state or {}).get('model')
        try:self.phase_state=advanced.make_state(c,m,self.phase_state)
        except ValueError as exc:QMessageBox.warning(self,'Invalid settings',str(exc));return
        self.completed=False;self.recipe_dirty();self.refresh_model();self.update_controls();self.say('Experimental settings changed; rerun inspection.')
        if not self.advanced_ready():QMessageBox.information(self,'Model selection','Selected advanced model is not fitted. Use cached feature refit or folder training before advanced inspection.')
    def advanced_train_dialog(self):
        if self.busy() or not self.model:return
        if not self.recipe_path:
            QMessageBox.information(self,'Advanced training','Save a Recipe first.');return
        ok,ng=self.select_pair('training')
        if not ok or not ng:return
        if Path(ok).resolve()==Path(ng).resolve():QMessageBox.warning(self,'Training','Use different folders.');return
        if default_recipe.protected(self.recipe_path):QMessageBox.warning(self,'Protected Recipe','Use Save Recipe As before training.');return
        doc=self.snapshot();w=Worker('advanced_train',samples=(ok,ng),recipe_snapshot=doc,recipe_path=self.recipe_path);w.training_progress.connect(self.training_status);self.start(w)
    def refit_dialog(self):
        if self.busy() or not self.recipe_path or not (self.phase_state or {}).get('model'):return
        if default_recipe.protected(self.recipe_path):QMessageBox.warning(self,'Protected Recipe','Use Save Recipe As before refitting.');return
        doc=self.snapshot();kind=advanced.settings(doc)['model_type']
        if QMessageBox.question(self,'Cached feature refit',f'Fit {kind.upper()} using retained training features only? This saves a new revision; use Save Recipe As first to retain a separate model recipe.')!=QMessageBox.StandardButton.Yes:return
        w=Worker('refit',recipe_snapshot=doc,recipe_path=self.recipe_path);w.training_progress.connect(self.training_status);self.start(w)
    def calibration_dialog(self):
        if self.busy() or not self.recipe_path or not (self.phase_state or {}).get('model'):return
        if QMessageBox.question(self,'Independent calibration','Use separate, representative calibration folders. Never reuse training or final test images. Continue?')!=QMessageBox.StandardButton.Yes:return
        ok,ng=self.select_pair('calibration')
        if not ok or not ng:return
        if Path(ok).resolve()==Path(ng).resolve():QMessageBox.warning(self,'Calibration','Use separate folders.');return
        if default_recipe.protected(self.recipe_path):QMessageBox.warning(self,'Protected Recipe','Use Save Recipe As before calibration.');return
        w=Worker('calibrate',samples=(ok,ng),recipe_snapshot=self.snapshot(),recipe_path=self.recipe_path);w.training_progress.connect(self.training_status);self.start(w)
    def cancel_inspection(self):
        if self.worker and self.worker.job in ('inspect','resume','validate'):
            self.worker.requestInterruption();self.cancel_btn.setEnabled(False);self.current.setText('Stopping safely; finishing in-flight work…')
    def resume_dialog(self):
        if self.busy():return
        folder=QFileDialog.getExistingDirectory(self,'Choose interrupted inspection folder',self.paths.start('results'))
        if not folder:return
        try:
            folder=Path(folder);meta=json.loads((folder/'checkpoint_manifest.json').read_text(encoding='utf-8'));doc=meta['snapshot'];files=[Path(x) for x in meta['files']]
            if (folder/'complete.json').exists():raise ValueError('Run already completed')
            if any(self.files.get(p.name) is None or self.files[p.name].resolve()!=p.resolve() for p in files):raise ValueError('Open the original image folder first')
            if recipe.digest(self.model)!=recipe.digest(doc['model']):raise ValueError('Load the original model before resuming')
            if run_checkpoint.phase_state(doc)!=meta['phase2'] or run_checkpoint.phase_state(resources.cap_snapshot(self.snapshot(),meta['phase2']['settings']['workers']))!=meta['phase2'] or [self.low,self.high]!=meta['thresholds'] or self.mode.currentText()!=meta['mode'] or dict(self.overrides)!=meta['overrides']:raise ValueError('Load matching original Recipe, direction and thresholds before resuming')
            self.completed=False;self.last_export=None;self.run_output=folder;self.run_recipe=doc;self._mixed_results=bool(set(self.records)-{p.name for p in files});self._result_identity=self.current_identity();self.run_started=time.monotonic();w=Worker('resume',files,folder,meta['mode'],meta['overrides'],doc['model'],thresholds=tuple(meta['thresholds']),recipe_snapshot=doc);w.chunk.connect(self.processed_chunk);self.start(w)
        except Exception as e:QMessageBox.warning(self,'Resume',str(e))
    def new_recipe(self):
        if self.busy() or not self.confirm_discard():return
        p=self.recipe_target()
        if not p:return
        try:self.activate_recipe(p,recipe.save(p,recipe.make(p.stem,None,.2,.8,'filename'),'New empty recipe'))
        except Exception as e:QMessageBox.warning(self,'Recipe',str(e))
    def open_recipe(self):
        if self.busy() or not self.confirm_discard():return
        p,_=QFileDialog.getOpenFileName(self,'Open Recipe',self.paths.start('recipe'),'Vision Recipe (*.vision)')
        if not p:return
        try:self.activate_recipe(p,recipe.load(p));self.paths.offer(self,'recipe',Path(p).parent)
        except Exception as e:QMessageBox.warning(self,'Recipe',str(e))
    def save_recipe(self):
        if self.busy():return False
        if self.recipe_path is None or default_recipe.protected(self.recipe_path):return self.save_recipe_as()
        try:
            doc=self.snapshot();doc['schema']=3;doc['phase2']=deepcopy(self.phase_state or advanced.make_state(advanced.DEFAULT));self.recipe_doc=recipe.save(self.recipe_path,doc,'Save settings');self.phase_state=deepcopy(doc['phase2']); self.refresh_model(); self.say('Recipe saved: '+str(self.recipe_path)); return True
        except Exception as e:QMessageBox.warning(self,'Recipe',str(e)); return False
    def save_recipe_as(self):
        if self.busy():return False
        p=self.recipe_target()
        if not p:return False
        try:
            doc=recipe.make(p.stem,self.model,self.low,self.high,self.mode.currentText(),self.current_roi()); 
            doc['schema']=3;doc['phase2']=deepcopy(self.phase_state or advanced.make_state(advanced.DEFAULT))
            self.recipe_doc=recipe.save(p,doc,'Saved copy');self.phase_state=deepcopy(doc['phase2']); self.recipe_path=p; self.refresh_model(); self.update_controls(); self.say('Recipe saved: '+str(p)); self.remember_recipe(p); return True
        except Exception as e:QMessageBox.warning(self,'Recipe',str(e)); return False
    def recipe_info(self):
        d=self.snapshot(); m=d['model']; samples=list(m['samples'].values()) if m else []; ng=sum(x['y'] for x in samples)
        QMessageBox.information(self,'Recipe Information',f"Name: {d['name']}\nPath: {self.recipe_path or 'Legacy / unsaved'}\nRevision: {d['revision']}\nModel: {m['version'] if m else 'Not trained'}\nOK: {len(samples)-ng} / NG: {ng}\nThresholds: {self.low} / {self.high}\nDirection: {self.mode.currentText()}\nROI: {roi.description(self.current_roi())}\nEngine: {d['engine']['id']}")
    def about_dialog(self):
        d=QDialog(self); d.setWindowTitle(tr('About Rework Vision')); l=QVBoxLayout(d); logo=QLabel(); logo.setPixmap(QPixmap(str(polish.ROOT/'logo.png')).scaled(150,150,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)); logo.setAlignment(Qt.AlignmentFlag.AlignCenter); l.addWidget(logo); l.addWidget(panel_heading('REWORK VISION · 3.6.4.5 Experimental')); l.addWidget(QLabel('Created By Yeram Hwang')); b=QDialogButtonBox(QDialogButtonBox.StandardButton.Close); b.rejected.connect(d.reject); l.addWidget(b); d.exec()
    def roi_dialog(self):
        if self.busy():return
        dialog=QDialog(self); dialog.setWindowTitle('Inspection ROI Settings'); dialog.resize(720,480); outer=QVBoxLayout(dialog); outer.addWidget(panel_heading('INSPECTION ROI SETTINGS')); body=QHBoxLayout(); outer.addLayout(body,1); layout=QVBoxLayout(); body.addLayout(layout,1); preview_layout=QVBoxLayout(); body.addLayout(preview_layout,1); preview_layout.addWidget(panel_heading('LIVE ROI PREVIEW')); view=QComboBox(); view.addItems(['TOP','BOTTOM']); preview_layout.addWidget(view); preview=polish.ROIPreview(); preview_layout.addWidget(preview,1); preview_layout.addWidget(QLabel('Cyan: edge / end · Amber: corner\nDashed cyan: merged corner mask\nSchematic — actual geometry varies by image.'))
        layout.addWidget(QLabel('Choose the ROI features used for model scoring.'))
        current=self.current_roi(); presets=QComboBox(); presets.addItems([p[0] for p in roi.PROFILES]+['Custom']); layout.addWidget(presets)
        boxes=[]; grid=QGridLayout(); layout.addLayout(grid)
        for i,(key,name) in enumerate(zip(roi.NAMES,roi.LABELS)):
            b=QCheckBox(name); b.setChecked(key in current['active_rois']); boxes.append(b); grid.addWidget(b,i//2,i%2)
        merge=QCheckBox('Merge corner pixels into side features'); merge.setChecked(current['merge_corners']); layout.addWidget(merge)
        note=QLabel(''); note.setWordWrap(True); layout.addWidget(note)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Create new Recipe'); outer.addWidget(buttons)
        buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject)
        def selected():return roi.config([n for n,b in zip(roi.NAMES,boxes) if b.isChecked()],merge.isChecked())
        def refresh(*_):
            preview.configure([n for n,b in zip(roi.NAMES,boxes) if b.isChecked()],merge.isChecked(),view.currentText()=='BOTTOM');
            try:
                c=selected(); change=c['merge_corners']!=current['merge_corners']; note.setText(roi.description(c)+'\n'+('New feature geometry: original OK/NG images required for batch training.' if change or not self.model else 'Refit from existing stored features; original images not required.')+'\nThe current Recipe stays unchanged.'); buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(c!=current)
            except ValueError as e:note.setText(str(e)); buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        def preset(i):
            if i<len(roi.PROFILES):
                _,names,m=roi.PROFILES[i]
                for n,b in zip(roi.NAMES,boxes):b.setChecked(n in names)
                merge.setChecked(m)
            refresh()
        def custom(*_):
            match=next((i for i,(_,names,m) in enumerate(roi.PROFILES) if list(names)==[n for n,b in zip(roi.NAMES,boxes) if b.isChecked()] and m==merge.isChecked()),len(roi.PROFILES)); presets.blockSignals(True); presets.setCurrentIndex(match); presets.blockSignals(False); refresh()
        presets.currentIndexChanged.connect(preset)
        for b in boxes:b.toggled.connect(custom)
        merge.toggled.connect(custom); view.currentTextChanged.connect(refresh); custom()
        if not dialog.exec():return
        c=selected()
        if self.pending and QMessageBox.question(self,'Pending labels','Creating a new Recipe clears queued labels. Continue?')!=QMessageBox.StandardButton.Yes:return
        if not self.confirm_discard():return
        target=self.recipe_target()
        if not target:return
        base=deepcopy(self.model) if self.model and c['merge_corners']==current['merge_corners'] else None
        doc=recipe.make(target.stem,None,self.low,self.high,self.mode.currentText(),c)
        # A refitted all-ROI model still carries explicit schema-2 feature metadata.
        if base is not None:doc['schema']=2; doc['settings'].update(c)
        w=Worker('roi_recipe',model=base,recipe_snapshot=doc,recipe_path=target); w.training_progress.connect(self.training_status); self.start(w)
    def recipe_history(self):
        if self.recipe_path is None:return
        folder=self.recipe_path.parent/(self.recipe_path.stem+'.history')
        p,_=QFileDialog.getOpenFileName(self,'Restore previous revision (creates a new revision)',str(folder),'Vision Recipe (*.vision)')
        if not p or not self.confirm_discard():return
        try:
            old=recipe.load(p); current=self.recipe_doc
            if old['id']!=current['id']:raise ValueError('Choose a revision of the current recipe')
            doc=deepcopy(current); doc['model']=old['model']; doc['settings']=old['settings']; doc['schema']=old['schema']; doc.pop('phase2',None); doc.update({'phase2':old['phase2']} if 'phase2' in old else {}); self.activate_recipe(self.recipe_path,recipe.save(self.recipe_path,doc,f"Restore revision {old['revision']}"))
        except Exception as e:QMessageBox.warning(self,'Recipe history',str(e))
    def open_folder(self):
        if self.busy():return
        from source_manager_ui361 import Dialog
        d=Dialog(self)
        if not d.exec():return
        if self.pending and not d.append.isChecked() and QMessageBox.question(self,'Replace queue','Replacing clears pending manual labels. Continue?')!=QMessageBox.StandardButton.Yes:return
        cfg=d.config
        if self.load_sources(cfg,append=d.append.isChecked()):d.settings.setValue('config',json.dumps(cfg))
    def load_sources(self,cfg,append=False,cancelable=True):
        target=Path((cfg['folders'][0]['path'] if cfg['folders'] else Path(cfg['files'][0]).parent))
        # Automatically exclude generated output trees, unless output is above source (then exclude generated children only).
        roots=[Path(x['path']).resolve() for x in cfg['folders']]
        cfg=dict(cfg);cfg['exclude']=list(cfg.get('exclude',[]))
        if append:cfg['preserve']=list(map(str,self.files.values()))
        else:cfg.pop('preserve',None)
        for v in (self.output or self.paths.get('results'),self.paths.get('exports')):
            if v and any(Path(v).resolve().is_relative_to(r) and Path(v).resolve()!=r for r in roots):cfg['exclude'].append(str(v))
        output=self.output or self.paths.get('results')
        if output:
            cfg['exclude'] += [str(Path(output)/x) for x in ('inspection_runs','selected_runs')]
        cfg['exclude']=list(dict.fromkeys(cfg['exclude']))
        previous=dict(self.files);previous_labels=dict(self.label_hashes361);previous_stats=getattr(self,'source_stats361',{})
        def commit(data):
            if append:
                old=(dict(self.records),dict(self.record_outputs),dict(self.geometry),dict(self.labels),set(self.pending),dict(self.overrides),self.last_export,self.run_recipe,self.run_output,self._result_identity,self._mixed_results)
            yield from self.commit_dataset(target,data)
            if append:
                rec,outputs,geo,labels,pending,overrides,export,run_recipe,run_output,ident,mixed=old
                keep={n for n,p in previous.items() if self.files.get(n)==p and previous_stats.get(n)==cfg.get('stats',{}).get(n) and n in previous_stats}
                self.records.update({n:r for n,r in rec.items() if n in keep});self.record_outputs.update({n:r for n,r in outputs.items() if n in keep});self.geometry.update({n:r for n,r in geo.items() if n in keep});self.labels.update({n:r for n,r in labels.items() if n in keep});self.label_hashes361.update({n:r for n,r in previous_labels.items() if n in keep});self.pending.update(pending&keep);self.overrides.update({n:r for n,r in overrides.items() if n in keep});self.last_export=export if len(keep)==len(previous) else None;self.run_recipe=run_recipe;self.run_output=run_output;self._result_identity=ident;self._mixed_results=mixed
                for n in keep:
                    if n in self.labels:self.cell(n,4,self.labels[n])
                    if n in self.records:
                        r=self.records[n];self.cell(n,7,r.get('category',''));self.cell(n,2,r.get('status',''));self.cell(n,1,r.get('orientation','UNKNOWN'));self.fill_scores(n,r)
                self.refresh_queue();self.update_controls()
            self.source_stats361=cfg.pop('stats',{});cfg.pop('preserve',None);self.source_config=cfg;self.say('Source scan: '+str(cfg.get('summary',{})));self.update_paths()
        dialog=dataset_loading_ui.LoadingDialog(self,cfg,commit,cancelable);dialog.exec()
        if dialog.error:QMessageBox.warning(self,'Folder loading',dialog.error)
        if dialog.committed and self.files:QTimer.singleShot(0,lambda:self.navigate(1) if not self.busy() and self.shown is None else None)
        return dialog.committed
    def choose_output(self):
        if self.busy():return
        p=self.paths.browse(self,'results','Output folder',self.output)
        if p:self.output=Path(p); self.update_paths(); self.update_controls()
    def update_paths(self):
        self._last_disk=0.;self._disk_text=''
        text=f'Input: {(str(len(self.source_config.get("folders",[])))+" folders" if getattr(self,"source_config",None) else self.source) or "—"}   |   Output: {self.output or "—"}'; self.path_label.setText(text); self.path_label.setToolTip(text)
    def reload(self, folder=None, cancelable=True):
        if isinstance(folder,bool):folder=None
        if self.busy() or not (folder or self.source):return False
        if folder is None and getattr(self,'source_config',None):return self.load_sources(self.source_config,append=cancelable,cancelable=cancelable)
        target=Path(folder or self.source)
        dialog=dataset_loading_ui.LoadingDialog(self,target,lambda data:self.commit_dataset(target,data),cancelable)
        dialog.exec()
        if dialog.error:QMessageBox.warning(self,'Folder loading',dialog.error)
        if not dialog.committed:return False
        if self.files:QTimer.singleShot(0,lambda: self.navigate(1) if self.source==target and not self.busy() and self.shown is None else None)
        return True
    def commit_dataset(self,target,data):
        self.selection_timer.stop();self.search_timer.stop()
        yield 'Preparing inspection table',0,0
        self.source=target;self.output=self.output or Path(self.paths.get('results'));self.files,self._metadata,new=data
        self.completed=False; self.records.clear(); self.record_outputs.clear(); self.geometry.clear(); self.preview_key=None; self.preview_cache.clear();self.preview_pending=None; self.last_export=None; self.labels.clear(); self.label_hashes361.clear(); self.pending.clear(); self.overrides.clear(); self.run_output=None; self.shown=None;self._result_identity=None;self._mixed_results=False
        self.table.blockSignals(True)
        try:self.rows={n:i for i,(n,_,_) in enumerate(new)};self.table.replace(new)
        finally:self.table.blockSignals(False)
        yield 'Sorting inspection table',0,0
        self.apply_sort()
        yield 'Applying queue filters',0,len(self.rows)
        visible=0;old=self.table.blockSignals(True);self.table.setUpdatesEnabled(False)
        try:
            for idx,(n,i) in enumerate(self.rows.items(),1):
                hidden=not self.row_matches(n);visible+=not hidden
                if self.table.isRowHidden(i)!=hidden:self.table.setRowHidden(i,hidden)
                if idx%256==0:yield 'Applying queue filters',idx,len(self.rows)
        finally:self.table.setUpdatesEnabled(True);self.table.blockSignals(old)
        self.update_category_summary();self.visible_count.setText(f'{visible:,} / {len(self.rows):,} images visible');self.queue_summary.setText('Failed: 0   |   ROI review: 0   |   Localized: 0')
        yield 'Finalizing inspection workspace',0,0
        self.update_paths(); self.progress.setRange(0,100);self.progress.setValue(0); self.count.setText(f'0 / {len(self.files)}'); self.current.setText(f'Loaded {len(self.files):,} images · Ready');self.say(f'Loaded {len(self.files)} images')
        for v in self.views:v.view.loaded_path=None
        self.clear_preview();self.update_controls()
    def selected(self):
        rows=self.table.store.rows;names=[]
        for index in self.table.selectionModel().selectedRows():
            i=index.row()
            if 0<=i<len(rows) and not self.table.isRowHidden(i):
                name=rows[i][0]
                if self.row_matches(name):names.append(name)
        return names
    def sort_header(self,col):
        if self.busy() or not self.files:return
        self.sort_order=(Qt.SortOrder.DescendingOrder if self.sort_col==col and self.sort_order==Qt.SortOrder.AscendingOrder else Qt.SortOrder.AscendingOrder)
        self.sort_col=col; self.apply_sort(); self.refresh_queue(); self.save_columns()
    def apply_sort(self):
        if self.sort_col is None or not self.files:return
        selected=set(self.selected()); item=self.table.item(self.table.currentRow(),0); current=item.data(Qt.ItemDataRole.UserRole) if item else None
        self.table.blockSignals(True)
        try:
            for i in range(self.table.rowCount()):
                if self.table.isRowHidden(i):self.table.setRowHidden(i,False)
            self.table.sortItems(self.sort_col,self.sort_order)
            self.rows={n:i for i,(n,_,_) in enumerate(self.table.store.rows)}
            h=self.table.horizontalHeader(); h.setSortIndicator(self.sort_col,self.sort_order); h.setSortIndicatorShown(True)
            sm=self.table.selectionModel(); sm.clearSelection()
            flags=QItemSelectionModel.SelectionFlag
            selection=QItemSelection()
            sorted_rows=sorted(self.rows[n] for n in selected if n in self.rows)
            from itertools import groupby
            for _,group in groupby(enumerate(sorted_rows),lambda v:v[1]-v[0]):
                block=[i for _,i in group];selection.select(self.table.model().index(block[0],0),self.table.model().index(block[-1],self.table.columnCount()-1))
            if sorted_rows:sm.select(selection,flags.Select|flags.Rows)
            if current in selected and current in self.rows:sm.setCurrentIndex(self.table.model().index(self.rows[current],0),flags.NoUpdate)
        finally:self.table.blockSignals(False)
    def update_controls(self):
        self.refresh_score_header()
        idle=not self.busy(); self.settings_btn.setEnabled(idle); self.cancel_btn.setText(tr('Pause Validation' if not idle and self.worker.job=='validate' else 'Cancel'));self.cancel_btn.setVisible(not idle and self.worker.job in ('inspect','resume','validate'));self.cancel_btn.setEnabled(not idle and not self.worker.isInterruptionRequested()); self.export_btn.setEnabled(idle); self.export_latest.setEnabled(idle and self.last_export is not None); self.export_saved.setEnabled(idle); self.validation_btn.setEnabled(idle and self.model is not None); self.recipe_btn.setEnabled(idle); self.recipe_actions['save'].setEnabled(idle); self.recipe_actions['history'].setEnabled(idle and self.recipe_path is not None); self.recipe_actions['train'].setEnabled(idle and self.model is not None and self.recipe_path is not None); self.recipe_actions['calibrate'].setEnabled(idle and self.recipe_path is not None and bool((self.phase_state or {}).get('model'))); self.recipe_actions['compare'].setEnabled(idle and self.model is not None); self.recipe_actions['refit'].setEnabled(idle and self.recipe_path is not None and bool((self.phase_state or {}).get('model'))); self.recipe_actions['calibrate'].setEnabled(idle and self.recipe_path is not None and self.advanced_ready()); has=bool(self.files);names=self.selected(); selected=bool(names); source=bool(self.source)
        output_ok=bool(self.output and self.source and self.output.resolve()!=self.source.resolve())
        ready=has and self.completed and len(self.records)==len(self.files) and bool(self.run_output)
        # Scores remain valid for reclassification only with the currently loaded model.
        current_version=self.model.get('version') if self.model else None
        fresh=ready and not self.results_stale(ignore_global=True) and not self._mixed_results
        controls=((self.open_btn,idle),(self.output_btn,idle and source),(self.run_btn,idle and has and output_ok and self.model is not None),(self.reload_btn,idle and source),(self.mode,idle and has),(self.threshold_btn,idle),(self.reclass_btn,idle and ready and fresh),(self.filter,has),(self.follow,has))
        for widget,state in controls:widget.setEnabled(bool(state))
        for v in self.views:v.fit_all_action.setEnabled(any(x.view.pix is not None for x in self.views))
        self.reclass_btn.setToolTip('Reclassify requires a complete inspection from a single run with the current model.'); self.run_selected_action.setEnabled(self.run_btn.isEnabled() and selected); self.run_all_action.setEnabled(self.run_btn.isEnabled()); self.resume_action.setEnabled(idle and has and self.model is not None)
        self.ok_btn.setEnabled(idle and bool(names)); self.ng_btn.setEnabled(idle and bool(names))
        self.clear_btn.setEnabled(idle and any(n in self.labels for n in names))
        if getattr(self,'_class_model',None) is not self.model or not hasattr(self,'_model_classes'):
            self._class_model=self.model;self._model_classes={v['y'] for v in self.model['samples'].values()} if self.model else set()
        available=set(self._model_classes)
        available.update(int(self.labels[n]=='NG') for n in self.pending if n in self.labels)
        self.train_btn.setEnabled(idle); self.train_pending_action.setEnabled(idle and bool(self.pending) and len(available)==2); self.batch_action.setEnabled(idle)
        self.training_summary.setText(f'{len(names)} selected  |  {len(self.pending)} pending training')
        self.table.horizontalHeader().setSectionsClickable(idle and has)
        self.shortcuts['Ctrl+O'].setEnabled(idle); self.shortcuts['Ctrl+Return'].setEnabled(self.run_btn.isEnabled());self.shortcuts['Ctrl+Shift+O'].setEnabled(idle and bool(names));self.shortcuts['Ctrl+Shift+N'].setEnabled(idle and bool(names));self.update_menu_state();self.update_stale_warning()

    def cell(self,name,col,value):
        if name in self.rows:
            item=self.table.item(self.rows[name],col); item.setText(str(value))
            if col in ui.SCORE_COLUMNS:item.setData(Qt.ItemDataRole.UserRole+1,None)
    def row_kind(self,n):
        r=self.records.get(n)
        if not r:return 'pending'
        if r.get('error') or not r.get('geometry_valid') or n not in self.geometry:return 'failed'
        if r.get('status')=='REVIEW_REQUIRED':return 'review'
        return 'localized'
    def record_limits(self,r,col):
        mode=r.get('decision_mode','legacy');lo=ui.number(r.get('ok_threshold'));hi=ui.number(r.get('high_ng_threshold'));lo=self.low if lo is None else lo;hi=self.high if hi is None else hi
        if col==3:return lo,hi
        if col==9 and mode in ('legacy','shadow'):return lo,hi
        if col==13 or (col==9 and mode=='advanced_only'):
            try:a=json.loads(r.get('advanced_details') or '{}')
            except (TypeError,ValueError):return None
            cfg=a.get('settings',{});return advanced.limits(cfg,cfg.get('model_type',a.get('ml_type','')),lo,hi)
        return None
    def row_matches(self,n):
        r=self.records.get(n,{});m=self._metadata.get(n,{});kind=self.row_kind(n);mode=self.filter.currentIndex();category=r.get('category');view=r.get('orientation',m.get('filename_orientation','UNKNOWN'));label=self.labels.get(n)
        return (self.source_filter.text().casefold() in str(self.files[n].parent).casefold() and ui.cell_matches(m.get('cell_id',n),self.search.text()) and ui.cell_matches(m.get('code2',''),self.lot_filter.text()) and (self.orientation_filter.currentIndex()==0 or view==self.orientation_filter.currentText()) and (self.label_filter.currentIndex()==0 or self.label_filter.currentIndex()==1 and not label or self.label_filter.currentIndex()==2 and label=='OK' or self.label_filter.currentIndex()==3 and label=='NG') and (mode==0 or mode==1 and (kind in ('failed','review') or category in CATEGORIES[1:]) or mode==2 and kind=='failed' or mode==3 and kind=='review' or mode>=4 and category==CATEGORIES[mode-4]))
    def style_row(self,n,i,kind):
        hidden=not self.row_matches(n)
        if self.table.isRowHidden(i)!=hidden:self.table.setRowHidden(i,hidden)
        if kind in ('failed','review'):self.cell(n,2,'! FAILED' if kind=='failed' else '! ROI REVIEW')
        self.table.dirty(i)
    def refresh_queue(self,*args):
        if not hasattr(self,'rows'):return
        self.refresh_score_header()
        counts={'failed':0,'review':0,'localized':0,'pending':0}
        old=self.table.blockSignals(True); self.table.setUpdatesEnabled(False)
        try:
            for n,i in self.rows.items():
                kind=self.row_kind(n); counts[kind]+=1
                hidden=not self.row_matches(n)
                if self.table.isRowHidden(i)!=hidden:self.table.setRowHidden(i,hidden)
            sm=self.table.selectionModel(); flags=QItemSelectionModel.SelectionFlag
            for index in sm.selectedRows():
                if self.table.isRowHidden(index.row()):sm.select(index,flags.Deselect|flags.Rows)
        finally:self.table.setUpdatesEnabled(True); self.table.blockSignals(old)
        self.update_category_summary()
        self.visible_count.setText(f"{sum(not self.table.isRowHidden(i) for i in self.rows.values()):,} / {len(self.rows):,} images visible")
        self.queue_summary.setText(f"Failed: {counts['failed']}   |   ROI review: {counts['review']}   |   Localized: {counts['localized']}")
        self.update_controls()
        if self.shown and self.shown in self.rows and self.table.isRowHidden(self.rows[self.shown]) and not self.selected():self.clear_preview()
    def direction_changed(self,*args):
        # A direction change can change extracted features even for a known label.
        self.pending.update(n for n in self.labels if n not in self.overrides)
        if hasattr(self,'table'):self.update_controls()
    def apply_override(self,v):
        if self.busy():return
        for n in self.selected():
            if v=='default':self.overrides.pop(n,None)
            else:self.overrides[n]=v
            self.cell(n,5,v)
            if n in self.labels:self.pending.add(n)
        self._mixed_results=bool(self.records);self.apply_sort(); self.refresh_queue()
    def table_context(self,pos):
        if self.busy():return
        index=self.table.indexAt(pos)
        if index.isValid() and not self.table.isRowHidden(index.row()):
            if not self.table.selectionModel().isRowSelected(index.row(),index.parent()):
                self.table.clearSelection(); self.table.selectRow(index.row())
        self.update_controls();menu=QMenu(self)
        for text,label,enabled in [('Mark Selected OK','OK',self.ok_btn.isEnabled()),('Mark Selected NG','NG',self.ng_btn.isEnabled()),('Clear Selected Labels',None,self.clear_btn.isEnabled())]:
            action=menu.addAction(text,lambda checked=False,v=label:self.mark(v)); action.setEnabled(enabled and index.isValid())
        submenu=menu.addMenu('Override Direction'); submenu.setEnabled(bool(self.selected()) and index.isValid())
        for v in ('default',)+MODES:
            action=submenu.addAction(v.upper() if v in ('top','bottom') else v.title(),lambda checked=False,value=v:self.apply_override(value))
            action.setCheckable(True); action.setChecked(bool(self.selected()) and all(self.overrides.get(n,'default')==v for n in self.selected()))
        menu.addSeparator();menu.addAction('Copy selected Cell IDs',self.copy_selected_ids); action=menu.addAction('Import Labels CSV',self.import_labels); action.setEnabled(bool(self.files))
        menu_icons(menu); menu.exec(self.table.viewport().mapToGlobal(pos))
    def set_label(self,n,label):
        if label is None:
            self.labels.pop(n,None); self.label_hashes361.pop(n,None); self.pending.discard(n); self.cell(n,4,''); return
        from source_manager361 import digest
        try:
            h=digest(self.files[n]);expected=self.records.get(n,{}).get('source_sha256')
            if expected and expected!=h:raise ValueError('Image changed after inspection')
        except (OSError,ValueError) as exc:self.say(str(exc));return
        self.label_hashes361[n]=h;self.labels[n]=label; self.cell(n,4,label)
        # Explicit marks are queued even if the file was previously trained:
        # the current direction may differ from its previous training direction.
        self.pending.add(n)
    def mark(self,label):
        if self.busy():return
        names=self.selected()
        if not names:return
        for n in names:self.set_label(n,label)
        self.apply_sort(); self.refresh_queue()
        if self.shown:self.show_image(self.shown)
        self.say(f'{len(names)} image(s): '+('labels cleared' if label is None else f'marked {label}'))
    def import_labels(self):
        if self.busy():return
        p,_=QFileDialog.getOpenFileName(self,'Import labels',self.paths.start('labels'),'CSV (*.csv)')
        if not p:return
        try:
            from source_manager361 import digest
            with open(p,encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            if rows and {'sha','path','label','id'}<=rows[0].keys():
                latest={}
                for r in sorted(rows,key=lambda r:int(r['id'])):latest[(r['sha'],r['path'])]=r
                queued={str(v.resolve()):n for n,v in self.files.items()};matched=0
                for r in latest.values():
                    n=queued.get(str(Path(r['path']).resolve()))
                    if n is None or digest(self.files[n])!=r['sha']:continue
                    label=r['label'].upper()
                    if label in ('OK','NG','CLEAR'):
                        self.set_label(n,None if label=='CLEAR' else label);matched+=1
                self.say(f'Imported {matched} hash-matched manual history labels (latest event only).')
            else:
                for r in rows:
                    n=r['filename'];label=r['manual_label'].upper()
                    if n in self.files and label in ('OK','NG'):self.set_label(n,label)
        except Exception as e:QMessageBox.warning(self,'Labels',str(e))
        self.apply_sort(); self.refresh_queue()
    def set_busy(self,value):
        self.update_controls()
    def start(self,w):
        self.worker=w; self.run_started=time.monotonic();self._last_progress=0.;self._last_summary=0.;self.operation_label.setText(w.job.replace('_',' ').title());self._peak_ram=0
        if w.job in ('inspect','validate','advanced_train','refit','calibrate') and w.recipe_snapshot and w.recipe_snapshot.get('phase2') and not (w.job=='validate' and w.records):
            # Runtime cap applies only to a fresh snapshot. Training saves recipe,
            # so leave its configuration intact; only cap inspection / validation.
            if w.job in ('inspect','validate'):
                w.recipe_snapshot=resources.cap_snapshot(w.recipe_snapshot,self.performance_config['workers'])
                if w.job=='inspect':self.run_recipe=w.recipe_snapshot
        self._training_stage=None; self.progress.setRange(0,100) if w.job in ('inspect','resume','classify') else self.progress.setRange(0,0); self.progress.setValue(0); self.count.setText('Working…'); self.set_busy(True); w.result.connect(self.finished_job); w.failed.connect(self.failed_job); w.finished.connect(self.cleanup); w.start()
    def cleanup(self):
        w=self.worker; self.worker=None; self.table.flush();self.operation_label.setText("Ready");self.apply_sort(); self.refresh_queue(); self.set_busy(False)
        if w and w.job in ("train","advanced_train","batch_train","refit"):QTimer.singleShot(500,self.workspace_monitor.kick)
        if w and getattr(w,"reset_queue",False) and self.source:self.reload(cancelable=False)
        if w:
            offer=getattr(w,"offer_export",False)
            if offer:QTimer.singleShot(0,self.export_dialog)
            popup=getattr(w,'completion_popup',None)
            if popup:QTimer.singleShot(0,popup)
            w.deleteLater()
    def run_inspection(self,selected_only=False):
        if self.busy():return
        if not self.files or not self.output or self.model is None:return
        if (self.phase_state or {}).get('settings',{}).get('mode') in ('advanced_only','ensemble') and not self.advanced_ready():QMessageBox.warning(self,'Advanced model unavailable','Fit the selected advanced model first, or choose Shadow.');return
        if any(self.output.resolve()==p.parent.resolve() for p in self.files.values()):QMessageBox.warning(self,'Output','Choose a separate output folder.'); return
        names=self.selected() if selected_only else list(self.files)
        if not names:return
        if self.engine_selector.currentData()!='ML Only':
            if self.overrides:
                QMessageBox.warning(self,tr('Inspection'),'Hybrid uses filename orientation. Clear manual overrides or select ML Only.');return
            import hybrid_ui
            hybrid_ui.Dialog(self,mode=self.engine_selector.currentData(),paths=[self.files[n] for n in names],selected_only=selected_only).exec()
            return
        try:
            root=self.output/('selected_runs' if selected_only else 'inspection_runs'); root.mkdir(parents=True,exist_ok=True)
            free=shutil.disk_usage(root).free
            if free<compact.LOW_SPACE_WARNING and QMessageBox.question(self,'Low disk space',f'Only {free/1e9:.2f} GB available. Continue report-only inspection?')!=QMessageBox.StandardButton.Yes:return
            compact.disk_check(root, len(names)*16384,reserve=100*1024**2)
            output=Path(mkdtemp(prefix='inspection_',dir=root))
        except OSError as e:QMessageBox.warning(self,'Output',str(e)); return
        self.completed=False; self.preview_key=None; self.preview_cache.clear();self.last_export=None
        if selected_only and self.records and self._result_identity!=self.current_identity():self._mixed_results=True
        if not selected_only or not self.records:self._result_identity=self.current_identity();self._mixed_results=False
        if not selected_only:self.records.clear(); self.record_outputs.clear()
        self.run_output=output; self.run_recipe=self.snapshot(); self.run_recipe['runtime_engine']=recipe.engine(); self.run_recipe['run_overrides']=dict(self.overrides); self.run_recipe['model_sha256']=recipe.digest(self.model); self.run_recipe['inspection_scope']='selected' if selected_only else 'all'; self.run_recipe['inspection_files']=names
        for n in names:
            self.records.pop(n,None); self.record_outputs.pop(n,None); self.geometry.pop(n,None)
            for col,val in [(2,'Pending'),(7,''),(1,self._metadata.get(n,{}).get('filename_orientation','UNKNOWN'))]+[(c,'—') for c in (*ui.SCORE_COLUMNS,15)]:self.cell(n,col,val)
        for v in self.views:v.view.loaded_path=None
        self.progress.setRange(0,100); self.progress.setValue(0); self.count.setText(f'0 / {len(names)}')
        if self.shown:self.show_image(self.shown)
        self.refresh_queue(); self.say(f'Inspection started: {len(names)} images ({"selected" if selected_only else "all"})')
        w=Worker('inspect',[self.files[n] for n in names],output,self.mode.currentText(),dict(self.overrides),self.model,thresholds=(self.low,self.high),recipe_snapshot=self.run_recipe); w.chunk.connect(self.processed_chunk); self.start(w)
    def threshold_view(self):
        return dash.threshold_view(advanced.settings({'phase2':self.phase_state}) if self.phase_state else {'mode':'legacy'},self.low,self.high,self.advanced_ready())
    def update_threshold_label(self):
        t=self.threshold_view(); self.threshold_label.setText('ACTIVE THRESHOLDS · '+t['label']+' · '+t['source']); self.active_limit_values[0].setText(f"{t['low']:.4f}"); self.active_limit_values[1].setText(f"{t['high']:.4f}"); self.recipe_inline_limits.setText(f"{tr('Normal')} {t['low']:.4f}  |  {tr('High NG')} {t['high']:.4f}"); self.recipe_inline_limits.setToolTip(t['detail']); self.threshold_detail.setText(t['detail']);self.threshold_label.setToolTip(t['detail']);self.active_limit_values[0].setToolTip(t['detail']);self.active_limit_values[1].setToolTip(t['detail'])
    def edit_thresholds(self):
        if self.busy():return
        t=self.threshold_view()
        if t['uses']:
            choice=QMessageBox(self); choice.setWindowTitle('Threshold scope'); choice.setText('Edit active '+t['label']+' limits or global defaults?'); active=choice.addButton('Active model',QMessageBox.ButtonRole.AcceptRole); glob=choice.addButton('Global defaults',QMessageBox.ButtonRole.ActionRole); choice.addButton(QMessageBox.StandardButton.Cancel); choice.setDefaultButton(active); choice.exec()
            if choice.clickedButton() not in (active,glob):return
            custom=choice.clickedButton()==active
        else:custom=False
        dlg=ThresholdDialog(t['low'] if custom else self.low,t['high'] if custom else self.high,[] if custom else list(self.records.values()),len(self.files),self,scope=t['label']+' Custom' if custom else 'Global')
        if custom:dlg.impact.setText('Custom limits apply to the next inspection; existing results are unchanged.')
        if dlg.exec():
            if custom:
                c=deepcopy(advanced.settings({'phase2':self.phase_state} if self.phase_state else None)); c['model_thresholds'][t['kind']]=list(dlg.values()); self.phase_state=advanced.make_state(c,(self.phase_state or {}).get('model'),self.phase_state); self.completed=False; self.update_controls()
            else:
                self.low,self.high=dlg.values()
                if self.recipe_doc is None:self.settings.setValue('low',self.low); self.settings.setValue('high',self.high)
            self.recipe_dirty();self.update_controls(); self.say('Thresholds changed. Save Recipe to persist; '+('rerun inspection to apply custom limits.' if custom else 'Reclassify when available.'))
    def reclassify(self):
        if self.busy():return
        if not self.completed or not self.records or len(self.records)!=len(self.files) or not self.run_output or self.results_stale(ignore_global=True) or self._mixed_results:
            QMessageBox.warning(self,'Reclassify','Complete an inspection first.'); return
        self.progress.setValue(0); self.say('Reclassifying existing scores (no inference)')
        try:
            self.output.mkdir(parents=True,exist_ok=True); compact.disk_check(self.output,len(self.files)*16384,reserve=100*1024**2); output=Path(mkdtemp(prefix='reclassified_',dir=self.output))
        except OSError as e:QMessageBox.warning(self,'Output',str(e)); return
        self.run_output=output; self.completed=False; self.last_export=None
        w=Worker('classify',list(self.files.values()),output,thresholds=(self.low,self.high),records=dict(self.records),samples=dict(self.geometry),recipe_snapshot={**(self.run_recipe or {}), 'reclassification_thresholds': [self.low,self.high]}); w.chunk.connect(self.processed_chunk); self.start(w)
    def validation_dialog(self,testing=False):
        if self.busy() or not self.model:return
        if (self.phase_state or {}).get('settings',{}).get('mode') in ('advanced_only','ensemble') and not self.advanced_ready():QMessageBox.warning(self,'Advanced model unavailable','Fit the selected advanced model first, or choose Shadow.');return
        dialog=QDialog(self); dialog.setWindowTitle('Model Validation'); dialog.resize(760,300)
        layout=QVBoxLayout(dialog); form=QFormLayout(); layout.addLayout(form); paths={}
        stage=QComboBox();stage.addItems(['Validation','Independent Testing']);stage.setCurrentIndex(1 if testing else 0);form.addRow('Dataset',stage)
        fields={}
        for name in ('OK','NG','Report output'):
            row=QHBoxLayout(); label=QLabel('No folder selected'); label.setWordWrap(True); row.addWidget(label,1); btn=QPushButton(tr('Browse…')); row.addWidget(btn)
            def browse(checked=False,n=name,l=label):
                key='reports' if n=='Report output' else ('validation' if stage.currentIndex()==0 else 'testing')+'_'+n.lower()
                p=QFileDialog.getExistingDirectory(dialog,n+' folder',nearest(paths[n])) if n=='Report output' and stage.currentIndex()==1 else self.paths.browse(dialog,key,n+' folder',paths.get(n))
                if p:paths[n]=p; l.setText(p)
            btn.clicked.connect(browse); form.addRow(name,row);fields[name]=label
        def fill(*_):
            for n,l in fields.items():
                key='reports' if n=='Report output' else ('validation' if stage.currentIndex()==0 else 'testing')+'_'+n.lower();paths[n]=self.paths.get(key) if n!='Report output' or stage.currentIndex()==0 else str(Path(self.paths.get(key))/'Testing');l.setText(paths[n])
        stage.currentIndexChanged.connect(fill);fill()
        t=self.threshold_view(); active_info=QLabel(f"{t['label']} · {t['source']} · OK < {t['low']:.4f} · High NG ≥ {t['high']:.4f}\n{t['detail']}"); active_info.setWordWrap(True); layout.addWidget(active_info)
        info=QLabel('Use manually verified images not used for training. Exact training files and known training Cell IDs are excluded. Only direct folder contents are scanned. No model or Recipe changes.'); info.setWordWrap(True); layout.addWidget(info)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Run Validation'); buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); layout.addWidget(buttons)
        if not dialog.exec():return
        if not all(Path(paths[n]).is_dir() for n in ('OK','NG')) or Path(paths['OK']).resolve()==Path(paths['NG']).resolve():QMessageBox.warning(self,'Validation','Choose two different existing image folders.');return
        if stage.currentIndex()==1 and QMessageBox.question(self,'Independent Testing','Use reserved test images only after model and thresholds are frozen. Continue?')!=QMessageBox.StandardButton.Yes:return
        self.progress.setRange(0,100); self.progress.setValue(0); self.current.setText('Preparing validation…')
        w=Worker('validate',samples=(paths['OK'],paths['NG']),output=Path(paths['Report output']),recipe_snapshot=self.snapshot()); w.recovery_root=self.paths.get('recovery')
        w.training_progress.connect(self.training_status); self.start(w)

    def validation_checkpoint_picker(self):
        root=Path(self.paths.get('recovery'))
        path,_=QFileDialog.getOpenFileName(self,'Choose validation recovery checkpoint',self.paths.start('recovery'),'Recovery checkpoint (*.json)')
        return path
    def validation_resume_dialog(self):
        if self.busy() or not self.model:return
        path=self.validation_checkpoint_picker()
        if not path:return
        try:
            saved=vrecovery.load(path);doc=resources.matching_validation_snapshot(self.snapshot(),vrecovery.signature,saved['fingerprint'])
            rows=saved['rows'];done=sum(bool(r['included'] and r.get('category') and not r.get('retry_required')) for r in rows);total=sum(r['included'] for r in rows)
            QMessageBox.information(self,'Validation Recovery',f'Completed: {done} / {total}\n'+('Inspection complete. Select a report destination.' if saved.get('inspection_complete') else 'Select the original or relocated OK and NG folders. Completed rows will be reused.'))
            if saved.get('inspection_complete'):
                ok=str(Path(next(r['source'] for r in saved['manifest'] if r['actual']=='OK')).parent);ng=str(Path(next(r['source'] for r in saved['manifest'] if r['actual']=='NG')).parent)
            else:
                ok=QFileDialog.getExistingDirectory(self,'Original or relocated OK folder',str(Path(next(r['source'] for r in saved['manifest'] if r['actual']=='OK')).parent));ng=QFileDialog.getExistingDirectory(self,'Original or relocated NG folder',str(Path(next(r['source'] for r in saved['manifest'] if r['actual']=='NG')).parent)) if ok else ''
                if not ok or not ng:return
            output=QFileDialog.getExistingDirectory(self,'Report output folder',self.paths.start('reports'))
            if not output:return
            w=Worker('validate',samples=(ok,ng),output=Path(output),recipe_snapshot=doc,records=path);w.training_progress.connect(self.training_status);self.start(w)
        except Exception as exc:QMessageBox.warning(self,'Validation Recovery',str(exc))
    def validation_partial_dialog(self):
        if self.busy():return
        path=self.validation_checkpoint_picker()
        if not path:return
        dest,_=QFileDialog.getSaveFileName(self,'Export incomplete validation rows',self.paths.save_start('exports','partial_validation.csv'),'CSV (*.csv)')
        if not dest:return
        try:vrecovery.partial(path,dest);QMessageBox.information(self,'Partial export','Saved completed rows only. Not a final validation report.')
        except Exception as exc:QMessageBox.warning(self,'Partial export',str(exc))
    def optimizer_dialog(self):
        if self.busy():return
        from optimizer_ui import open_optimizer
        open_optimizer(self)
    def import_model_dialog(self):
        if self.busy() or not self.recipe_path:return
        path,_=QFileDialog.getOpenFileName(self,'Import trained models',self.paths.start('recipe'),'Recipe (*.vision)')
        if not path:return
        try:
            other=recipe.load(path);doc=self.snapshot();cfg=advanced.settings(doc); bank=advanced.model_bank(other.get('phase2'));existing=advanced.model_bank(self.phase_state)
            added=[]
            for k,m in bank.items():
                if k not in existing and advanced.compatible(m,doc,cfg):existing[k]=m;added.append(k.upper())
            if not added:raise ValueError('No new compatible models. Existing models are never overwritten.')
            self.phase_state=advanced.make_state(cfg,(self.phase_state or {}).get('model'),{'models':existing});self.completed=False;self.recipe_dirty();self.refresh_model();self.update_controls();self.say('Imported '+', '.join(added)+'; Save Recipe to persist.')
        except Exception as exc:QMessageBox.warning(self,'Import model',str(exc))
    def open_validation_history(self):
        if self.busy():return
        d=QDialog(self);d.setWindowTitle('Validation History');d.resize(1000,480);v=QVBoxLayout(d)
        root=Path(self.paths.get('reports'));label=QLabel(str(root));v.addWidget(label)
        t=QTableWidget(0,8);t.setHorizontalHeaderLabels(['Completed (local)','Recipe','Model','Mode','Model Normal','Model High NG','NG missed','Review count']);t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);v.addWidget(t)
        def load():
            from datetime import datetime
            t.setSortingEnabled(False);t.setRowCount(0)
            for p in sorted([*root.glob('*/metrics.json'),*root.glob('Testing/*/metrics.json')],reverse=True):
                try:
                    m=json.loads(p.read_text(encoding='utf-8'));cfg=m.get('advanced_settings',{});kind=cfg.get('model_type','');lo,hi=advanced.limits(cfg,kind,m['settings']['low'],m['settings']['high']) if kind else (m['settings']['low'],m['settings']['high']);date=datetime.fromisoformat(m['created']).astimezone().strftime('%Y-%m-%d %H:%M:%S');values=[date,m['recipe_name'],kind.upper(),cfg.get('mode','legacy'),lo,hi,m['matrix']['NG'][CATEGORIES[0]],m['manual_review_count']]
                    i=t.rowCount();t.insertRow(i)
                    for j,x in enumerate(values):
                        item=QTableWidgetItem();item.setData(Qt.ItemDataRole.DisplayRole,x);item.setData(Qt.ItemDataRole.UserRole,str(p));t.setItem(i,j,item)
                except (OSError,ValueError,KeyError,TypeError):continue
            t.setSortingEnabled(True);t.sortItems(0,Qt.SortOrder.DescendingOrder)
        def open_path(p):
            try:self.validation_summary(json.loads(Path(p).read_text(encoding='utf-8')),str(Path(p).parent))
            except Exception as exc:QMessageBox.warning(d,'Validation history',str(exc))
        def selected(*_):
            item=t.currentItem()
            if item:open_path(item.data(Qt.ItemDataRole.UserRole))
        def change():
            nonlocal root
            p=self.paths.browse(d,'reports','Choose report parent',root)
            if p:root=Path(p);label.setText(p);load()
        def browse():
            p,_=QFileDialog.getOpenFileName(d,'Open validation metrics',self.paths.start('reports'),'Validation metrics (metrics.json);;JSON (*.json)')
            if p:open_path(p)
        r=QHBoxLayout();v.addLayout(r)
        for name,fn in [('Change report folder',change),('Browse metrics.json',browse),('Open selected',selected)]:
            b=QPushButton(name);b.clicked.connect(fn);r.addWidget(b)
        t.cellDoubleClicked.connect(selected);load();d.exec()
    def validation_summary(self,summary,folder):
        dialog=QDialog(self); dialog.setWindowTitle('Validation Results'); dialog.resize(920,660); outer=QVBoxLayout(dialog);scroll=QScrollArea();scroll.setWidgetResizable(True);body=QWidget();layout=QVBoxLayout(body);scroll.setWidget(body);outer.addWidget(scroll)
        layout.addWidget(QLabel(f'Model v{summary["model_version"]} · Evaluated {summary["evaluated"]} / {summary["found"]} · Excluded {summary["excluded"]}'))
        cards=QGridLayout();layout.addLayout(cards)
        for i,(label,key) in enumerate([('NG CAPTURE','ng_capture'),('OK ACCEPTANCE','ok_acceptance'),('HIGH NG OVERKILL','overkill'),('MANUAL REVIEW','manual_review_rate')]):
            val=summary.get(key);box=QLabel(label+'\n'+('N/A' if val is None else f'{val:.2%}'));box.setAlignment(Qt.AlignmentFlag.AlignCenter);theme.local(box,'background:#263b4d;color:#eef5fc;font-weight:700;font-size:15px;padding:12px;border-radius:5px');cards.addWidget(box,0,i)
        table=QTableWidget(2,3); table.setHorizontalHeaderLabels(['OK Candidate','Need Review','High NG Candidate']); table.setVerticalHeaderLabels(['Actual OK','Actual NG']); table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch); table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers); table.setMaximumHeight(125)
        for i,a in enumerate(('OK','NG')):
            for j,c in enumerate(CATEGORIES):
                item=QTableWidgetItem(str(summary['matrix'][a][c])); item.setTextAlignment(Qt.AlignmentFlag.AlignCenter);item.setBackground(QColor('#502b35' if i==1 and j==0 else '#203d34' if i==0 and j==0 else '#493b25' if j==1 else '#263b4d')); table.setItem(i,j,item)
        layout.addWidget(table); form=QFormLayout(); layout.addLayout(form)
        for label,key in [('Underkill (NG → OK)','underkill'),('Underkill 95% upper bound*','underkill_upper95'),('Overkill (OK → High NG)','overkill'),('High NG Recall','high_ng_recall'),('NG Capture incl. Review','ng_capture'),('High NG Precision','high_ng_precision'),('Review Rate','review_rate'),('Inspection Issue Rate','roi_or_inspection_issue_rate')]:
            v=summary[key]; form.addRow(label,QLabel('N/A' if v is None else f'{v:.2%}'))
        if summary.get('comparison'):
            compare=QTableWidget(len(summary['comparison']),7);compare.setHorizontalHeaderLabels(['Model / Mode','Evaluated','NG missed','NG capture','OK accepted','OK High NG','Manual review']);compare.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);compare.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            names={'lr_category':'Logistic Regression','rf_category':'Random Forest','xgb_category':'XGBoost','legacy_category':'Legacy LR','hybrid_category':'Hybrid','advanced_category':'Advanced Only','ensemble_category':'Ensemble'}
            for i,(key,m) in enumerate(summary['comparison'].items()):
                pct=lambda v:'N/A' if v is None else f'{v:.2%}'
                matrix=m['matrix'];miss=matrix['NG'][CATEGORIES[0]];review=m.get('manual_review_count',m['evaluated']-sum(matrix[a][CATEGORIES[0]] for a in ('OK','NG')))
                for j,v in enumerate([names.get(key,key),m['evaluated'],miss,pct(m['ng_capture']),pct(m['ok_acceptance']),matrix['OK'][CATEGORIES[2]],review]):compare.setItem(i,j,QTableWidgetItem(str(v)))
            compare.setMinimumHeight(260);layout.addWidget(compare)
            layout.addWidget(panel_heading('MANUAL REVIEW WORKLOAD'))
            for key,m in summary['comparison'].items():
                line=QHBoxLayout();label=QLabel(names.get(key,key));label.setMinimumWidth(145);line.addWidget(label);bar=QProgressBar();bar.setRange(0,1000);pct=m.get('manual_review_rate',0) or 0;bar.setValue(round(pct*1000));bar.setFormat(f'{pct:.1%} · {m.get("manual_review_count",0):,}');line.addWidget(bar,1);layout.addLayout(line)
        if summary.get('by_orientation'):
            layout.addWidget(panel_heading('TOP / BOTTOM'))
            for name,part in summary['by_orientation'].items():
                m=part.get('current',{});layout.addWidget(QLabel(f"{name}: {m.get('evaluated',0):,} images · NG missed {m.get('matrix',{}).get('NG',{}).get(CATEGORIES[0],0)} · review {m.get('manual_review_count',0):,}"))
        if summary.get('model_provenance'):
            info=QLabel('Model provenance: '+ ' | '.join(f'{k.upper()}: {v["origin"]} ({v["fingerprint"][:12]})' for k,v in summary['model_provenance'].items()));info.setWordWrap(True);layout.addWidget(info)
        cm=summary.get('cell_metrics',{});label=QLabel(f'Complete cell pairs: {cm.get("evaluated",0)} · incomplete/ambiguous: {summary.get("cell_incomplete_or_ambiguous",0)}. Full model comparison and Brier score in metrics.json. *Assumes independent representative samples.');label.setWordWrap(True);layout.addWidget(label)
        note=QLabel(('WARNING: Both classes are required for a complete evaluation. ' if not summary['valid_two_class'] else '')+f'Unknown Cell IDs: {summary["unknown_cell_ids"]}. Image-level candidate results; not a production release decision.'); note.setWordWrap(True); layout.addWidget(note)
        out=QLabel(folder); out.setWordWrap(True); out.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse); layout.addWidget(out)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close); buttons.rejected.connect(dialog.reject); op=buttons.addButton('Open Report Folder',QDialogButtonBox.ButtonRole.ActionRole);op.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))); outer.addWidget(buttons); dialog.exec()

    def batch_dialog(self):
        if self.busy():return
        dialog=QDialog(self); dialog.setWindowTitle('Batch Training'); dialog.resize(590,230)
        layout=QVBoxLayout(dialog); form=QFormLayout(); layout.addLayout(form)
        mode=QComboBox(); mode.addItems(['Initial training — new Recipe','Additional training — current Recipe']); form.addRow('Training mode',mode)
        if self.recipe_path is not None:mode.setCurrentIndex(1)
        profile=QComboBox(); profile.addItem('Current Recipe ROI configuration')
        profile.addItems([p[0] for p in roi.PROFILES]); form.addRow('Initial ROI profile',profile)
        profile.setEnabled(mode.currentIndex()==0); mode.currentIndexChanged.connect(lambda i:profile.setEnabled(i==0))
        paths={}; labels={}
        for name in ('OK','NG'):
            row=QHBoxLayout(); label=QLabel('No folder selected'); label.setWordWrap(True); row.addWidget(label,1); labels[name]=label
            btn=QPushButton(tr('Browse…')); row.addWidget(btn); clear=QPushButton('Clear'); row.addWidget(clear)
            def browse(checked=False,n=name):
                p=self.paths.browse(dialog,'training_'+n.lower(),n+' training folder',paths.get(n))
                if p:
                    paths[n]=p; labels[n].setText(p+' · '+str(len(image_files(p)))+' images')
            def reset(checked=False,n=name):
                paths.pop(n,None); labels[n].setText('No folder selected')
            btn.clicked.connect(browse); clear.clicked.connect(reset); form.addRow(name+' folder',row)
            p=self.paths.get('training_'+name.lower())
            if Path(p).is_dir():paths[name]=p;label.setText(p+' · '+str(len(image_files(p)))+' images')
        layout.addWidget(QLabel('Folder labels are ground truth. Only images directly in each folder are included.\nInitial training requires both classes. Additional training may use one class.\nDuplicates are skipped; conflicting labels stop the batch.'))
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Start Training'); buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); layout.addWidget(buttons)
        if not dialog.exec():return
        initial=mode.currentIndex()==0
        if not paths or (initial and len(paths)!=2):QMessageBox.warning(self,'Batch training','Select the required folders.'); return
        if initial:
            if self.pending and QMessageBox.question(self,"Pending labels","A new Recipe clears the current queued labels. Continue?")!=QMessageBox.StandardButton.Yes:return
            if not self.confirm_discard():return
            target=self.recipe_target()
            if not target:return
            c=self.current_roi() if profile.currentIndex()==0 else roi.config(*roi.PROFILES[profile.currentIndex()-1][1:]); doc=recipe.make(target.stem,None,self.low,self.high,self.mode.currentText(),c); model=None
        else:
            if self.recipe_path is None:QMessageBox.warning(self,'Batch training','Save or open a Recipe before additional batch training.'); return
            if default_recipe.protected(self.recipe_path):QMessageBox.warning(self,'Protected Recipe','Use Save Recipe As before training.');return
            target=self.recipe_path; doc=self.snapshot(); model=deepcopy(self.model)
        self.progress.setRange(0,100); self.progress.setValue(0); self.current.setText('Preparing batch training…'); self.count.setText('Working…')
        w=Worker('batch_train',samples=(paths.get('OK'),paths.get('NG')),model=model,mode=doc['settings']['mode'],recipe_snapshot=doc,recipe_path=target)
        w.training_progress.connect(self.training_status); self.start(w)

    def train_model(self):
        if self.busy():return
        if default_recipe.protected(self.recipe_path):QMessageBox.warning(self,'Protected Recipe','Use Save Recipe As before training.');return
        samples=[(self.files[n],v,self.overrides.get(n,self.mode.currentText())) for n,v in self.labels.items() if n in self.pending]
        if not samples:QMessageBox.warning(self,'Training','Select images and mark OK or NG first.'); return
        from feedback_ui361 import Dialog
        d=Dialog(self,len(samples),self.advanced_ready())
        if not d.exec():return
        if not self.recipe_path:QMessageBox.warning(self,'Training','Save a new experimental Recipe first.');return
        self.progress.setRange(0,100); self.progress.setValue(0); self.count.setText(f'0 / {len(samples)}'); self.current.setText('Preparing training…')
        self.say(f'Training on {len(samples)} new labeled selections + retained data')
        w=Worker('train',samples=samples,model=deepcopy(self.model),recipe_snapshot=self.snapshot() if self.recipe_doc is not None else None,recipe_path=self.recipe_path);w.feedback_config=d.config;w.feedback_hashes={str(self.files[n]):self.label_hashes361.get(n) for n in self.pending if n in self.files};w.feedback_advanced=self.advanced_ready(); w.training_progress.connect(self.training_status); self.start(w)
    def training_status(self,i,total,stage):
        stage_key=stage.split(' · ',1)[0];now=time.monotonic()
        if getattr(self,'_training_stage',None)!=(stage_key,total) or i==0:self._training_stage=(stage_key,total);self._stage_started=now;self._stage_initial=i
        elapsed=max(.001,now-self._stage_started);done=i-self._stage_initial
        speed=done/elapsed if done>0 else 0
        rate=f' · {speed:.1f} items/s · ETA {(total-i)/speed/60:.1f} min' if total>0 and elapsed>=1 and speed>0 else ''
        if i!=total and i!=0 and now-self._last_progress<self.performance_config["refresh"]/1000:return
        self._last_progress=now;self.current.setText(stage+rate)
        if total<=0:self.progress.setRange(0,0); self.count.setText('Working…')
        else:
            self.progress.setRange(0,100); self.progress.setValue(round(i/total*100)); self.count.setText(f'{i} / {total}')
    def processed_chunk(self,items):
        self.table.blockSignals(True)
        try:
            for i,total,n,r,g in items:
                self.records[n]=r; self.record_outputs[n]=self.worker.output
                if g is not None:self.geometry[n]=g
                else:self.geometry.pop(n,None)
                self.cell(n,7,r.get('category','')); self.cell(n,2,r.get('status',''));self.cell(n,1,r.get('orientation') or self._metadata.get(n,{}).get('filename_orientation','UNKNOWN')); self.fill_scores(n,r); self.style_row(n,self.rows[n],self.row_kind(n))
                if r.get('error') or r.get('warning'):self.log.appendPlainText(f"{n}: {r.get('error') or r.get('warning')}",'ERROR' if r.get('error') else 'WARNING')
                if r.get('category') in ('Need Review','High NG Candidate'):self.log.appendPlainText(f"{r.get('cell_id',n)} · {r.get('orientation','')} · {r['category']} · Score: {self.table.store.rows[self.rows[n]][2].get(9)}",'REVIEW' if r['category']=='Need Review' else 'NG')
        finally:self.table.blockSignals(False)
        self.refresh_score_header()
        now=time.monotonic()
        if now-self._last_progress<self.performance_config['refresh']/1000 and i!=total:return
        self._last_progress=now;self.progress.setValue(round(i/total*100)); self.count.setText(f'{i} / {total}'); elapsed=max(.001,time.monotonic()-self.run_started); speed=i/elapsed; self.current.setText(f'{self.worker.job.title()} · {i}/{total} · {speed:.1f} img/s · ETA {(total-i)/speed/60:.1f} min · {n}')
        now=time.monotonic()
        if now-self.last_follow>=max(1,self.performance_config['refresh']/1000) or i==total:
            self.last_follow=now
            self.visible_count.setText(f'{sum(not self.table.isRowHidden(j) for j in self.rows.values()):,} / {len(self.rows):,} images visible')
            self.update_category_summary()
            kinds={'failed':0,'review':0,'localized':0}
            for name in self.records:kinds[self.row_kind(name)]+=1
            self.queue_summary.setText(f"Failed: {kinds['failed']}   |   ROI review: {kinds['review']}   |   Localized: {kinds['localized']}")
            if self.follow.isChecked() and not self.table.isRowHidden(self.rows[n]):self.table.selectRow(self.rows[n]);self.table.setCurrentIndex(self.table.model().index(self.rows[n],0));self.table.scrollToItem(self.table.item(self.rows[n],0)); self.show_image(n)
            elif self.shown and (self.shown in {x[2] for x in items} or i==total):self.show_image(self.shown)
    def open_saved_results(self):
        if self.busy():return
        p,_=QFileDialog.getOpenFileName(self,'Open completed inspection results',str(self.output or self.paths.start('results')),'Inspection results (results.csv)')
        if not p:return
        try:self.last_export=compact.load_saved_report(p); self.update_controls(); self.export_dialog()
        except Exception as e:QMessageBox.warning(self,'Saved results',str(e))
    def export_dialog(self):
        if self.busy() or not self.last_export:return
        rows,folder,geometry=self.last_export
        report_folder=folder
        dlg=QDialog(self); dlg.setWindowTitle('Export inspection results'); l=QVBoxLayout(dlg)
        l.addWidget(QLabel(f'{len(rows):,} images inspected. CSV and geometry already saved.'))
        summary=timing.read(report_folder)
        if summary and summary.get('elapsed_seconds') is not None:
            l.addWidget(QLabel('Inspection elapsed: '+timing.duration(summary['elapsed_seconds'])+(' (partial timing)' if not summary.get('timing_complete') else '')))
        else:l.addWidget(QLabel('Inspection timing unavailable for this report.'))
        cats=[]
        for c in CATEGORIES:
            box=QCheckBox(f'{c} ({sum(r["category"]==c for r in rows):,})'); box.setChecked(self.settings.value('export_cat361_'+c,c!=CATEGORIES[0],type=bool)); cats.append(box); l.addWidget(box)
        original=QCheckBox('Original images'); original.setChecked(self.settings.value('export_original361',True,type=bool)); overlay=QCheckBox(tr('Inspection Overlay')); overlay.setChecked(self.settings.value('export_overlay361',False,type=bool));l.addWidget(original); l.addWidget(overlay)
        fmt=QComboBox(); fmt.addItems(['JPG (quality 90)','PNG (lossless)']);fmt.setCurrentIndex(self.settings.value('export_fmt361',0,type=int)); l.addWidget(fmt)
        folder=Path(report_folder); dest=QLabel('Run folder: '+str(folder)); dest.setWordWrap(True); l.addWidget(dest); split=QCheckBox('Separate TOP / BOTTOM');split.setChecked(self.settings.value('export_split361',True,type=bool));l.addWidget(split); merge=QCheckBox(tr("Merge Review & High NG"));merge.setChecked(self.settings.value("export_merge363",False,type=bool));l.addWidget(merge); info=QLabel(); info.setWordWrap(True); l.addWidget(info)
        buttons=QDialogButtonBox(); go=buttons.addButton('Export Results',QDialogButtonBox.ButtonRole.AcceptRole); skip=buttons.addButton('Skip Export',QDialogButtonBox.ButtonRole.RejectRole); l.addWidget(buttons)
        sizes={}
        for r in rows:
            try:sizes[r['filename']]=Path(r['source_path']).stat().st_size
            except OSError:sizes[r['filename']]=0
        def update(*_):
            chosen=[r for r in rows if cats[CATEGORIES.index(r['category'])].isChecked()]; est=sum(sizes[r['filename']] for r in chosen) if original.isChecked() else 0
            if overlay.isChecked():est+=len(chosen)*(322000 if fmt.currentIndex()==0 else 2084000)
            try:free=shutil.disk_usage(nearest(folder)).free
            except OSError:free=0
            fmt.setEnabled(overlay.isChecked()); go.setEnabled(bool(chosen) and (original.isChecked() or overlay.isChecked()) and free>=est+compact.RESERVE)
            from export_layout363 import category_folder
            folders=sorted({category_folder(r['category'],merge.isChecked()) for r in chosen});preview=', '.join(folders)+(' / TOP, BOTTOM, UNKNOWN' if split.isChecked() else '')
            info.setText('Output: '+preview+'\n'+f'{len(chosen):,} images · estimated {est/1e9:.3f} GB · free {free/1e9:.2f} GB\n1 GiB minimum free space; warning below 20 GB. Overlay size is approximate.')
        for box in cats+[original,overlay,merge,split]:box.toggled.connect(update)
        fmt.currentIndexChanged.connect(update); buttons.accepted.connect(dlg.accept); buttons.rejected.connect(dlg.reject); update()
        if dlg.exec():
            try:folder.mkdir(parents=True,exist_ok=True)
            except OSError as exc:QMessageBox.warning(self,'Export',str(exc));return
            choices=[c for c,b in zip(CATEGORIES,cats) if b.isChecked()]
            chosen=[r for r in rows if r["category"] in choices]; estimate=(sum(sizes[r["filename"]] for r in chosen) if original.isChecked() else 0)+(len(chosen)*(322000 if fmt.currentIndex()==0 else 2084000) if overlay.isChecked() else 0)
            if shutil.disk_usage(folder).free-estimate<compact.LOW_SPACE_WARNING and QMessageBox.question(self,'Low disk space','Estimated remaining free space is below 20 GB. Continue export?')!=QMessageBox.StandardButton.Yes:return
            self.settings.setValue('export_merge363',merge.isChecked());self.settings.setValue('export_split361',split.isChecked());self.settings.setValue('export_original361',original.isChecked());self.settings.setValue('export_overlay361',overlay.isChecked());self.settings.setValue('export_fmt361',fmt.currentIndex())
            for c,b in zip(CATEGORIES,cats):self.settings.setValue('export_cat361_'+c,b.isChecked())
            w=Worker('export',samples=(Path(folder),rows,geometry,choices,original.isChecked(),overlay.isChecked(),'jpg' if fmt.currentIndex()==0 else 'png'),records=report_folder);w.export_split=split.isChecked();w.export_merge=merge.isChecked(); w.training_progress.connect(self.training_status); self.start(w)
    def layer_changed(self,*_):
        self.preview_key=None
        if self.shown:self.show_image(self.shown)
    def finished_job(self,result):
        if getattr(self.worker,'timing_warning',None):self.log.appendPlainText('Timing report: '+self.worker.timing_warning,'WARNING')
        timing_result=getattr(self.worker,'timing_summary',None)
        if timing_result:self.say(f"{timing_result['operation'].title()} elapsed: {timing.duration(timing_result['elapsed_seconds'])} · {timing_result['elapsed_seconds']:.2f} s")
        if self.worker.job in ('inspect','resume','validate') and result is None:
            self.completed=False; self.progress.setRange(0,100);self.count.setText('Cancelled');self.current.setText('Inspection cancelled · checkpoint retained');self.say('Resume folder: '+str(self.worker.output));return
        if self.worker.job=='calibrate':
            self.recipe_doc=result;self.phase_state=deepcopy(result['phase2']);self.completed=False;self.refresh_model();self.progress.setRange(0,100);self.progress.setValue(100);self.count.setText('Done');self.current.setText('Calibration complete');self.say('Calibration saved. Use an untouched test set for validation.');return
        if self.worker.job in ('advanced_train','refit'):
            doc,skipped,recovery=result;self.recipe_doc=doc;self.phase_state=deepcopy(doc['phase2']);self.completed=False;self.refresh_model()
            self.progress.setRange(0,100);self.progress.setValue(100);self.count.setText('Done');self.current.setText('Advanced training completed · Rerun inspection')
            m=doc['phase2']['model'];ng=sum(x['y'] for x in m['samples'].values());message=f'{m["type"].upper()} training completed. Saved revision {doc["revision"]}. OK: {len(m["samples"])-ng}; NG: {ng}; skipped: {len(skipped)}.\nRecovery: {recovery}\nRerun inspection.'
            self.log.appendPlainText(message,'SUCCESS');self.statusBar().showMessage('Advanced training completed')
            for item in skipped:self.log.appendPlainText(item,'WARNING')
            if recovery.startswith('Backup failed'):self.log.appendPlainText(recovery,'WARNING')
            self.worker.completion_popup=lambda:QMessageBox.information(self,'Advanced Training Summary',message);return
        if self.worker.job=='export':
            folder,count,errors=result; self.current.setText('Export complete'); self.progress.setRange(0,100); self.progress.setValue(100); self.count.setText('Done'); self.say(f'Export: {folder} · {count} requested · {errors} errors')
            self.worker.completion_popup=lambda:QMessageBox.information(self,'Export complete',f'{count} requested; {errors} errors. See export.csv.\n{folder}')
        elif self.worker.job=='validate':
            summary,folder=result; self.progress.setRange(0,100); self.progress.setValue(100); self.count.setText('Done'); self.current.setText('Validation complete'); self.say('Validation report: '+folder); self.settings.setValue('last_validation',folder); self.worker.completion_popup=lambda:self.validation_summary(summary,folder)
        elif self.worker.job=='roi_recipe':
            self.recipe_path=Path(self.worker.recipe_path); self.recipe_doc=result; self.phase_state=deepcopy(result.get('phase2')); self.model=deepcopy(result['model']); self.completed=False; self.pending.clear(); self.labels.clear(); self.records.clear(); self.record_outputs.clear(); self.geometry.clear(); self.preview_key=None; self.last_export=None; self.run_recipe=None; self.worker.reset_queue=True
            self.refresh_model(); self.progress.setRange(0,100); self.progress.setValue(100); self.count.setText('Done'); self.current.setText('ROI Recipe created · Rerun inspection' if self.model else 'ROI Recipe created · Batch training required'); self.say('New ROI Recipe: '+str(self.recipe_path))
        elif self.worker.job=='batch_train':
            model,summary,doc=result
            if doc is not None:
                self.recipe_path=Path(self.worker.recipe_path); self.recipe_doc=doc; self.phase_state=deepcopy(doc.get('phase2')); self.model=model
                self.completed=False; self.refresh_model()
                if (self.phase_state or {}).get('model'):self.say('Legacy model changed. Advanced ML is disabled until Train advanced model is run again.')
                # A new recipe must not inherit queued labels or old inspection records.
                if self.worker.recipe_snapshot['revision']==0:
                    self.pending.clear(); self.labels.clear(); self.records.clear(); self.record_outputs.clear(); self.geometry.clear(); self.preview_key=None; self.last_export=None; self.run_recipe=None
                    self.worker.reset_queue=True
            self.progress.setRange(0,100); self.progress.setValue(100); self.count.setText('Done'); self.current.setText('Batch training complete · Rerun inspection' if doc else 'No new training samples · Model unchanged')
            message=f"Found: {summary['found']}\nAdded OK: {summary['added_ok']}\nAdded NG: {summary['added_ng']}\nDuplicates: {summary['duplicates']}\nFailed: {len(summary['skipped'])}\n"+('Recipe saved.' if doc else 'Model and Recipe unchanged.')
            self.say(message)
            for failure in summary['skipped']:self.log.appendPlainText(failure,'WARNING')
            self.worker.completion_popup=lambda:QMessageBox.information(self,'Batch Training Summary',message+'\nSee Live Log for failed files.')
        elif self.worker.job=='train':
            new_model,skipped,doc=result
            if doc is not None:self.recipe_doc=doc;self.phase_state=deepcopy(doc.get('phase2'))
            self.progress.setRange(0,100); self.progress.setValue(100); self.count.setText('Done'); self.current.setText('Training complete · Rerun inspection for updated scores')
            self.model=new_model
            if getattr(self.worker,'feedback_advanced',False):self.say('Advanced candidate refit; validate before operational use.')
            elif (self.phase_state or {}).get('model'):self.say('Legacy model changed. Advanced ML is disabled until Train advanced model is run again.')
            skipped_names={str(v).split(':',1)[0] for v in skipped}
            if not getattr(self.worker,'feedback_report',None) or self.worker.feedback_report.get('status')=='complete':self.pending.difference_update(Path(f).name for f,_,_ in self.worker.samples if Path(f).name not in skipped_names)
            self.completed=False; self.refresh_model(); self.say(f'Training complete; {len(skipped)} skipped. Rerun inspection for updated scores.');
            for s in skipped:self.log.appendPlainText(s,'WARNING')
            feedback=getattr(self.worker,'feedback_report',None)
            if feedback:
                message='Dataset sync: '+feedback['status']+' · '+str({k:sum(e.get('status')==k for e in feedback['entries']) for k in ('added','already_present','not_trained','copy_failed')});self.say(message);self.worker.completion_popup=lambda:QMessageBox.information(self,'Dataset feedback',message+'\n'+feedback.get('error',''))
        else:
            rows,folder=result
            if self.worker.job=='classify':self._result_identity=self.current_identity()
            self.completed=(len(rows)==len(self.files) and all(self.record_outputs.get(n)==self.worker.output for n in self.files)); self.current.setText('Inspection complete'); self.count.setText('Done'); self.progress.setValue(100)
            self.last_export=(rows,Path(folder),{r['filename']:self.geometry[r['filename']] for r in rows if r['filename'] in self.geometry}); self.worker.offer_export=True
            self.say(f'Finished: {len(rows)} images · report: {folder}')
    def failed_job(self,error):
        if getattr(self.worker,'timing_warning',None):self.log.appendPlainText('Timing report: '+self.worker.timing_warning,'WARNING')
        if self.worker.job in ('inspect','resume','classify'):self.completed=False;self._mixed_results=True
        self.progress.setRange(0,100); self.count.setText('Failed'); self.current.setText('Operation failed'); self.statusBar().showMessage(error); self.log.appendPlainText(error,'ERROR'); self.worker.completion_popup=lambda:QMessageBox.warning(self,'Error',error)
    def clear_preview(self):
        self.shown=None;self.preview_key=None;self.preview_pending=None;self.preview_title.setText('No image selected');self.details.clear();self.trace.clear()
        self._syncing=True
        try:
            for v in self.views:v.view.set_file(None,'No image selected')
        finally:self._syncing=False
    def selection_changed(self):
        s=self.selected()
        if s:
            item=self.table.item(self.table.currentRow(),0)
            current=item.data(Qt.ItemDataRole.UserRole) if item else None
            self.show_image(current if current in s else s[0])
        elif not self.busy() and self.shown:self.clear_preview()
        self.update_controls()
    def show_image(self,n):
        if n not in self.files:return
        if self.shown!=n:self._jump_index=-1
        self.shown=n; r=self.records.get(n,{});m=self._metadata.get(n,{})
        self.preview_title.setText(f"{m.get('cell_id',n)}  ·  {r.get('orientation',m.get('filename_orientation','UNKNOWN'))}")
        self._syncing=True
        try:
            if not self.views[0].isHidden():self.views[0].view.set_file(self.files[n])
        finally:self._syncing=False
        error=('ROI unavailable: '+r['error']) if r.get('error') else ('Inspection geometry unavailable' if r else 'Pending inspection')
        try:st=self.files[n].stat();stamp=(st.st_size,st.st_mtime_ns)
        except OSError:stamp=None
        flags=tuple(a.isChecked() for a in self.layers); key=(n,id(r),flags,self.opacity.value(),stamp,id(self.geometry.get(n)))
        if self.views[1].isHidden():self.preview_key=None;self.preview_pending=None
        elif self.preview_key!=key:
            self.preview_key=key;self._syncing=True
            try:self.views[1].view.set_file(None,'Generating overlay…' if r.get('geometry_valid') else error)
            finally:self._syncing=False
            if r.get('geometry_valid'):
                self.request_preview(n,r,flags,key)
            else:self.preview_pending=None
        info={**m,**r,'filename':n,'human_label':self.labels.get(n,''),'override':self.overrides.get(n,'default')}; scores=ui.scores(r); info['primary_detection']=ui.response_label(scores[15],r) if r else '—'; self.details.display(info,'—' if scores[9] is None else f'{scores[9]:.4f}') if self.detail_tabs.currentIndex()==0 and not self.bottom_split.isHidden() else None
        if self.model and not self.bottom_split.isHidden() and self.detail_tabs.currentIndex()==0:
            try:
                key=r.get('source_sha256');sample=self.model['samples'].get(key) if key else None
                if sample:
                    import numpy as np
                    self.details.appendPlainText(f'\nCurrent model training label: {"NG" if sample["y"] else "OK"}\nStored-feature score: {learning.score(self.model,np.array(sample["x"])):.4f}')
                else:self.details.appendPlainText('\nTraining membership: no recorded exact match' if key else '\nTraining membership: inspect first to verify hash')
            except OSError:pass
        if self.detail_tabs.currentIndex()==2 and not self.bottom_split.isHidden():self.trace.setPlainText('\n'.join(ui.analysis_snapshot(r)['trace']) if r else 'Run inspection first.')
        if not self.busy():self.update_controls()
    def show_score_details(self, row, column):
        item=self.table.item(row,0)
        if item is None:return
        name=item.data(Qt.ItemDataRole.UserRole)
        r=self.records.get(name,{})
        if not r:
            QMessageBox.information(self,'Inspection analysis','Run inspection first.'); return
        dialog=AnalysisDialog(r,self.model.get('version') if self.model else None,self)
        dialog.exec()
    def fit_all(self):
        for v in self.views:v.view.fit_image()
    def focus_view(self,v):
        if self.focused is v:
            for x in self.views:x.show()
            self.image_split.setSizes(self.saved_sizes or [1,1]); self.focused=None
        else:
            if self.focused is None:self.saved_sizes=self.image_split.sizes()
            self.focused=v
            for x in self.views:x.setVisible(x is v)
        if self.shown:self.show_image(self.shown)
    def toggle_table(self):
        if self.right.isHidden():self.right.show(); self.main_split.setSizes(self.table_sizes or [1050,520]); self.table_btn.setText(tr('Hide table'))
        else:self.table_sizes=self.main_split.sizes(); self.right.hide(); self.table_btn.setText(tr('Show table'))
    def toggle_bottom(self):
        if self.bottom_split.isHidden():self.bottom_split.show(); self.left_split.setSizes(self.bottom_sizes or [620,200]); self.bottom_btn.setText(tr('Hide details'))
        else:self.bottom_sizes=self.left_split.sizes(); self.bottom_split.hide(); self.bottom_btn.setText(tr('Show details'))
        self.detail_tab_changed(self.detail_tabs.currentIndex())
    def reset_layout(self):
        self.set_recipe_panel_mode('compact')
        if self.focused:self.focus_view(self.focused)
        if self.right.isHidden():self.toggle_table()
        if self.bottom_split.isHidden():self.toggle_bottom()
        self.main_split.setSizes([1050,520]); self.left_split.setSizes([620,200]); self.image_split.setSizes([510,510]); self.fit_all();self.save_workspace()
    def closeEvent(self,event):
        if self.busy() or self.preview_worker is not None:QMessageBox.information(self,'Working','Wait for the current operation or image preview to finish before closing.'); event.ignore()
        elif not self.confirm_discard():event.ignore()
        else:
            try:wqt.save_preferences(self)
            except Exception as e:self.say("Workspace preferences: "+str(e))
            self.workspace_monitor.close();self.log.flush(); self.save_columns(); self.save_workspace(); event.accept()

def main():
    app=QApplication(sys.argv); app.setApplicationName('ReworkVision'); app.setOrganizationName('ReworkVision'); app.setStyle('Fusion'); theme.apply(app,"Dark",12,STYLE); polish.install(app); w=Window(); w.show(); w.startup_default_recipe(); sys.exit(app.exec())
if __name__=='__main__':main()
