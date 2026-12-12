"""Separate shadow workspace; no modification of active inspection or recipes."""
from language_ui import tr
import json,threading,queue,re
from pathlib import Path
from datetime import datetime
from PySide6.QtCore import QSettings,QTimer,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QFormLayout,QHBoxLayout,QLabel,QLineEdit,QPushButton,QFileDialog,QComboBox,QSpinBox,QDoubleSpinBox,QCheckBox,QPlainTextEdit,QMessageBox,QProgressBar,QScrollArea,QWidget,QGridLayout)
import dl_jobs,hybrid_resume36 as hybrid_run
import workspace364 as ws
from model_registry36 import Registry
from comparison_checkpoint import read
import recipe
from hardware_ui import defaults
from hybrid_policy import MODES
class Dialog(QDialog):
    def __init__(self,parent,mode=None,paths=None,selected_only=False):
        super().__init__(parent);self.parent_window=parent;self.queue_all=list(parent.files.values());self.queue_selected=[parent.files[n] for n in parent.selected() if n in parent.files];self.setWindowTitle(tr('Unified Hybrid Inspection') if paths is not None else '3.6.4.4 Experimental — '+tr('Hybrid Shadow Inspection…'));self.setMinimumSize(440,320);screen=parent.screen().availableGeometry();self.resize(min(900,screen.width()-24),min(760,screen.height()-64));self.settings=QSettings('ReworkVision','DLRuntime');self.stop=threading.Event();self.q=queue.Queue();self.thread=None;self.resume_config=None;self.stage='Ready';self.out=None;self.ed={};self.path_buttons={};self.controls=[]
        l=QVBoxLayout(self);scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumHeight(80);body=QWidget();content=QVBoxLayout(body);scroll.setWidget(body);l.addWidget(scroll,1);self.scroll=scroll;note=QLabel(tr('SHADOW ONLY — operational ML results remain unchanged. No automatic release.\nUse approved local images in a dedicated folder; do not select held-out Test data.'));note.setWordWrap(True);content.addWidget(note);self.form=QFormLayout();self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows);self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow);content.addLayout(self.form)
        self.form.addRow(tr('Active primary recipe'),QLabel(str((parent.recipe_doc or {}).get('name','No recipe'))))
        self.scope=QComboBox();self.scope.addItem(tr('All loaded images (image queue)'), 'all');self.scope.addItem(tr('Selected image rows'), 'selected');self.scope.addItem(tr('Single image folder'), 'folder');self.form.addRow(tr('Inspection scope'),self.scope);self.controls.append(self.scope)
        self.path('folder',tr('Image folder'),str(parent.source or ''),False);self.path('python',tr('Python executable'),dl_jobs.default_python(self.settings.value('python','')),True);self.path('model',tr('DL model or queue folder'),self.settings.value('bg_model',''),False);self.path('weights',tr('ResNet18 weights (orientation model only)'),dl_jobs.default_weights(self.settings.value('weights',''),self.ed['python'].text()),True);self.path('output',tr('Output parent'),parent.paths.get('exports'),False)
        self.kind=QComboBox();
        for label,value in [('BG-03 PatchCore','bg03'),('Orientation PatchCore (MS-01 / MS-03)','orientation'),('EfficientAD ROI model','efficientad'),('Registered TOP / BOTTOM models','mixed')]:self.kind.addItem(tr(label),value)
        self.form.addRow(tr('DL model type'),self.kind);self.controls.append(self.kind);self.kind.currentIndexChanged.connect(self.kind_changed)
        self.mode=QComboBox();
        for m in MODES:self.mode.addItem(tr(m),m)
        self.mode.setCurrentIndex(MODES.index(mode or 'Hybrid Selective'));self.form.addRow(tr('Comparison mode'),self.mode);self.controls.append(self.mode)
        self.lower=self.num(tr('Selective OK routing lower'),.05,0,1);self.upper=self.num(tr('Selective OK routing upper'),.90,0,1);self.top=self.num(tr('BG-03 TOP Border75 Top5 threshold'),0.5,0,2);self.bottom=self.num(tr('BG-03 BOTTOM P99 threshold'),0.5,0,2)
        self.device=QComboBox();self.device.addItems(['cpu','auto','cuda']);self.form.addRow(tr('DL compute device'),self.device);self.controls.append(self.device);self.transition=QCheckBox(tr('Allow CPU / CUDA runtime transition (shadow only)'));self.form.addRow(self.transition);self.controls.append(self.transition);r=defaults();self.threads=self.integer(tr('CPU threads'),r['threads'],1,r['thread_max']);self.batch=self.integer(tr('Patch batch'),r['batch'],1,r['batch_max']);self.device.currentTextChanged.connect(self.apply_device_defaults);self.limit=self.integer(tr('Max images (0 = all)'),0,0,1000000)
        self.copy=QCheckBox(tr('Copy disagreement images (approved local storage only)'));self.form.addRow(self.copy);self.controls.append(self.copy)
        self.auto_export=QCheckBox(tr('Auto export flagged originals'));self.form.addRow(self.auto_export);self.controls.append(self.auto_export)
        
        self.margin=self.num(tr("Orientation PatchCore safety margin"),.0001,0,.01);self.margin.setSingleStep(.00001)
        self.merge=QCheckBox(tr("Merge Review & High NG"));self.merge.setChecked(parent.settings.value("export_merge363",False,type=bool));self.form.addRow(self.merge);self.controls.append(self.merge)
        self.split=QCheckBox(tr("Separate TOP / BOTTOM"));self.split.setChecked(parent.settings.value("export_split361",True,type=bool));self.form.addRow(self.split);self.controls.append(self.split)
        self.scope_count=QLabel();self.scope_count.setWordWrap(True);self.form.addRow(tr('Inspection image count'),self.scope_count)
        if paths is not None:
            if selected_only:self.queue_selected=list(paths)
            else:self.queue_all=list(paths)
        self.scope.setCurrentIndex(self.scope.findData('selected' if selected_only else ('all' if self.queue_all else 'folder')))
        self.scope.currentIndexChanged.connect(self.scope_changed);self.scope_changed()
        self.status=QLabel(tr('Ready'));self.status.setWordWrap(True);l.addWidget(self.status);self.bars={};self.session_start=None;self.elapsed=QLabel('');l.addWidget(self.elapsed)
        for key in ('ML primary','DL secondary'):
            bar=QProgressBar();bar.setRange(0,1);bar.setValue(0);bar.setFormat(tr(key)+' · %v / %m');l.addWidget(bar);self.bars[key]=bar
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMinimumHeight(100);content.addWidget(self.log,1);r=QGridLayout();l.addLayout(r);self.start=QPushButton(tr('Run Shadow Inspection'));self.cancel=QPushButton(tr('Pause'));self.resume=QPushButton(tr('Resume Existing Run'));self.resume.clicked.connect(self.restore);self.save_exit=QPushButton(tr('Save & Exit'));self.save_exit.clicked.connect(self.pause_exit);self.save_exit.setEnabled(False);self.exit_after=False;self.open=QPushButton(tr('Open Result Folder'));self.cancel.setEnabled(False);self.open.setEnabled(False)
        for i,w in enumerate((self.start,self.cancel,self.resume,self.save_exit,self.open)):r.addWidget(w,i//3,i%3)
        self.results=QPushButton(tr("Inspection results"));self.results.setEnabled(False);r.addWidget(self.results,1,2);self.results.clicked.connect(self.show_results);self.start.clicked.connect(self.begin);self.cancel.clicked.connect(self.stop.set);self.open.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out))));self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
        if ws.active() and ws.portable('queue',''):self.kind.setCurrentIndex(self.kind.findData('orientation'))
        self.kind_changed()
    def scope_changed(self,*args):
        scope=self.scope.currentData();folder=scope=='folder'
        self.ed['folder'].setReadOnly(not folder);self.path_buttons['folder'].setEnabled(folder)
        paths=self.queue_all if scope=='all' else self.queue_selected
        self.scope_count.setText(tr('Direct files in selected folder') if folder else f'{len(paths):,} images · {len({str(Path(p).parent) for p in paths}):,} source folders')
    def kind_changed(self,*args):
        kind=self.kind.currentData();key={'bg03':'bg_model','orientation':'orientation_queue','efficientad':'ea_model','mixed':'mixed_placeholder'}[kind];self.ed['model'].setText(ws.portable({'bg03':'bg03','orientation':'queue','efficientad':'efficientad','mixed':'recipe'}[kind],self.settings.value(key,'')) if kind!='mixed' else '');self.top.setEnabled(kind=='bg03');self.bottom.setEnabled(kind=='bg03');self.ed['weights'].setEnabled(kind=='orientation');self.ed['model'].setEnabled(kind!='mixed');self.top.setToolTip('BG-03 only. Other models use their stored exact thresholds.');self.bottom.setToolTip('BG-03 only. Other models use their stored exact thresholds.')
    def pause_exit(self):
        self.exit_after=True;self.stop.set()
    def restore(self):
        folder=QFileDialog.getExistingDirectory(self,tr('Resume Existing Run'),str(self.out or self.ed['output'].text()))
        if not folder:return
        try:
            cfg=read(Path(folder)/'hybrid_resume_config.json')
            if 'safety_margin' not in cfg:raise ValueError('Resume this earlier run in its original 3.6.x version')
            if cfg['schema']!=1 or Path(cfg['output']).resolve()!=Path(folder).resolve():raise ValueError('Unsupported checkpoint or moved run folder')
            self.resume_config=cfg;self.begin()
        except Exception as exc:self.resume_config=None;QMessageBox.warning(self,tr('Settings'),str(exc))
    def show_results(self):
        from unified_results import Results
        Results(self,self.out).exec()
    def apply_device_defaults(self,device):
        r=defaults(device);self.threads.setRange(1,r['thread_max']);self.batch.setRange(1,r['batch_max']);self.threads.setValue(r['threads']);self.batch.setValue(r['batch'])
    def path(self,k,label,value,file):
        w=QLineEdit(str(value or ''));b=QPushButton(tr('Browse…'));r=QHBoxLayout();r.addWidget(w);r.addWidget(b);self.form.addRow(label,r);self.ed[k]=w;self.path_buttons[k]=b;w.setMinimumWidth(0);self.controls.extend((w,b))
        def choose():
            v=QFileDialog.getOpenFileName(self,label,w.text())[0] if file else QFileDialog.getExistingDirectory(self,label,w.text())
            if v:w.setText(v)
        b.clicked.connect(choose)
    def num(self,label,v,a,b):
        w=QDoubleSpinBox();w.setDecimals(9);w.setRange(a,b);w.setValue(v);w.setSingleStep(.01);self.form.addRow(label,w);self.controls.append(w);return w
    def integer(self,label,v,a,b):
        w=QSpinBox();w.setRange(a,b);w.setValue(v);self.form.addRow(label,w);self.controls.append(w);return w
    def begin(self):
        p={k:w.text().strip() for k,w in self.ed.items()};mode=self.mode.currentData();kind=self.kind.currentData()
        cfg=self.resume_config;self.resume_config=None;mixed=None;resume=cfg is not None
        try:
            if resume:
                self.out=Path(cfg['output']);doc=read(self.out/'recipe_snapshot.json')
                if self.out.resolve()!=Path(cfg['output']).resolve():raise ValueError('Run folder changed')
                self.kind.setCurrentIndex(self.kind.findData(cfg['model_kind']));self.mode.setCurrentIndex(self.mode.findData(cfg['mode']));self.device.setCurrentText(cfg['device']);self.threads.setValue(cfg['threads']);self.batch.setValue(cfg['batch']);self.limit.setValue(cfg['limit']);self.lower.setValue(cfg['lower']);self.upper.setValue(cfg['upper']);self.top.setValue(cfg['top']);self.bottom.setValue(cfg['bottom']);self.copy.setChecked(cfg['copy_disagreements']);self.transition.setChecked(cfg['allow_runtime_transition']);self.auto_export.setChecked(cfg['auto_export']);self.margin.setValue(cfg['safety_margin']);self.merge.setChecked(cfg['merge_export']);self.split.setChecked(cfg['split_export']);
                for key,value in [('folder',cfg['folder']),('python',cfg['python']),('model',cfg['model']),('weights',cfg['weights']),('output',str(self.out.parent))]:self.ed[key].setText(value)
                if recipe.digest(self.parent_window.snapshot())!=cfg['recipe_sha256']:raise ValueError('Active recipe differs from saved inspection; load original recipe before resume')
                args=(cfg['folder'],self.out,doc,cfg['python'],cfg['model'],cfg['mode'],cfg['lower'],cfg['upper'],cfg['top'],cfg['bottom'],cfg['threads'],cfg['batch'],cfg['limit']);copy=cfg['copy_disagreements'];device=cfg['device'];transition=cfg['allow_runtime_transition'];auto_export=cfg['auto_export'];paths=cfg['selected_paths'];kind=cfg['model_kind'];mixed=cfg['mixed'];p['weights']=cfg['weights']
                if QMessageBox.question(self,tr('Shadow only'),tr('Resume saved configuration and input list?'))!=QMessageBox.StandardButton.Yes:return
            else:
                scope=self.scope.currentData();paths=None if scope=='folder' else list(self.queue_all if scope=='all' else self.queue_selected)
                if not p['output'] or (paths is None and (not p['folder'] or not Path(p['folder']).is_dir())):raise ValueError('Select image and output folders')
                if paths is not None and not paths:raise ValueError('No images in selected scope')
                if paths is not None and getattr(self.parent_window,'overrides',{}):raise ValueError('Hybrid uses filename orientation. Clear manual overrides or select ML Only.')
                if paths is not None:p['folder']=str(Path(paths[0]).parent)
                if mode!='ML Only' and kind=='mixed':
                    mixed=Registry().selected()
                    if not Path(p['python']).is_file():raise ValueError('Select valid Python runtime')
                if mode!='ML Only' and kind!='mixed':
                    needed={'bg03':('model.json','banks.npz','resnet18.pth'),'orientation':('queue_summary.json','MS-01/MB-01_banks.npz','MS-03/MB-01_banks.npz'),'efficientad':('model.json','efficientad.pt','validation_calibration.json','scores.csv')}[kind]
                    if not Path(p['python']).is_file() or not all(Path(p['model'],n).is_file() for n in needed) or (kind=='orientation' and not Path(p['weights']).is_file()):raise ValueError('Select valid Python and model artifacts')
                doc=self.parent_window.snapshot();self.out=Path(p['output'])/('HybridShadow_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));args=(p['folder'],self.out,doc,p['python'],p['model'],mode,self.lower.value(),self.upper.value(),self.top.value(),self.bottom.value(),self.threads.value(),self.batch.value(),self.limit.value());copy=self.copy.isChecked();device=self.device.currentText();transition=self.transition.isChecked();auto_export=self.auto_export.isChecked()
                if QMessageBox.question(self,tr('Shadow only'),tr('Confirm approved data, no held-out Test images, no production release or automatic disposition.'))!=QMessageBox.StandardButton.Yes:return
        except Exception as exc:QMessageBox.warning(self,'Settings',str(exc));return
        if not resume:self.settings.setValue({'bg03':'bg_model','orientation':'orientation_queue','efficientad':'ea_model','mixed':'mixed_placeholder'}[kind],p['model']);self.settings.setValue('weights',p['weights']);self.settings.setValue('python',p['python']);self.settings.sync()
        margin=self.margin.value();merge=self.merge.isChecked();split=self.split.isChecked()
        self.parent_window.settings.setValue("export_merge363",merge);self.parent_window.settings.setValue("export_split361",split)
        self.stop.clear();self.exit_after=False;self.resume.setEnabled(False);self.save_exit.setEnabled(True);
        for bar in self.bars.values():bar.setRange(0,1);bar.setValue(0)
        self.stage='Starting';self.log.clear();self.session_start=__import__('time').monotonic();self.start.setEnabled(False);self.cancel.setEnabled(True);self.open.setEnabled(False);self.results.setEnabled(False)
        for w in self.controls:w.setEnabled(False)
        def work():
            try:r=hybrid_run.run(*args,lambda s:setattr(self,'stage',s),self.stop.is_set,copy,device,transition,selected_paths=paths,auto_export=auto_export,model_kind=kind,weights=p['weights'],mixed=mixed,resume=resume,safety_margin=margin,merge_export=merge,split_export=split)
            except Exception as exc:r={'status':'failed','error':str(exc)}
            self.q.put(r)
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();self.timer.start(250)
    def poll(self):
        self.status.setText(tr('Pause requested; saving checkpoint…') if self.stop.is_set() else self.stage)
        if self.session_start is not None:self.elapsed.setText(tr('Session elapsed')+': '+__import__('time').strftime('%H:%M:%S',__import__('time').gmtime(__import__('time').monotonic()-self.session_start)))
        match=re.search(r'(ML primary|DL secondary) (\d+)/(\d+)',self.stage)
        if match:
            bar=self.bars[match[1]];bar.setRange(0,int(match[3]));bar.setValue(int(match[2]))
        try:r=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();
        if r.get('requested_images'):
            self.bars['ML primary'].setRange(0,r['requested_images']);self.bars['ML primary'].setValue(r['images'])
        if r.get('routed'):
            self.bars['DL secondary'].setRange(0,r['routed']);self.bars['DL secondary'].setValue(r['dl_completed'])
        self.status.setText(tr(r['status'].upper()));self.log.setPlainText(json.dumps(r,indent=2));self.start.setEnabled(True);self.cancel.setEnabled(False);self.resume.setEnabled(True);self.save_exit.setEnabled(False);self.open.setEnabled(self.out.is_dir());self.results.setEnabled((self.out/'shadow_results.csv').is_file())
        for w in self.controls:w.setEnabled(True)
        self.top.setEnabled(self.kind.currentData()=='bg03');self.bottom.setEnabled(self.kind.currentData()=='bg03');self.ed['weights'].setEnabled(self.kind.currentData()=='orientation');self.ed['model'].setEnabled(self.kind.currentData()!='mixed')
        self.scope_changed()
        if self.exit_after and r['status']!='failed':self.accept()
    def reject(self):
        if self.thread and self.thread.is_alive():self.stop.set();return
        super().reject()
    def closeEvent(self,event):
        if self.thread and self.thread.is_alive():self.stop.set();event.ignore();return
        super().closeEvent(event)
