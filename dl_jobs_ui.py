import workspace364 as ws
"""Modal offline DL tools. Main model never loads torch or changes its decisions."""
from language_ui import tr
import json,os,queue,threading,time,re
from pathlib import Path
from datetime import datetime
from PySide6.QtCore import QSettings,QTimer,QUrl,Qt
from PySide6.QtGui import QDesktopServices,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLineEdit,QPushButton,QFileDialog,QComboBox,QSpinBox,QDoubleSpinBox,QLabel,QPlainTextEdit,QMessageBox,QCheckBox,QProgressBar,QScrollArea,QTableWidget,QTableWidgetItem,QHeaderView,QInputDialog)
import dl_jobs,dl_model_store
from hardware_ui import defaults

def fresh(root,prefix):return str(Path(root)/f'{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}')
class Dialog(QDialog):
    def __init__(self,parent,mode):
        super().__init__(parent);self.spatial=mode=="spatial_benchmark";self.background=mode.startswith("bg_") or self.spatial;mode="benchmark" if self.spatial else mode.removeprefix("bg_");self.mode=mode;self.setWindowTitle({'benchmark':'PatchCore Scoring Benchmark','train':'Train PatchCore','evaluate':'Evaluate PatchCore','inspect':'PatchCore Folder Inspection','diagnose':'PatchCore Anomaly Diagnostics','calibrate':'Freeze PatchCore Thresholds'}[mode]+(' · Spatial / ROI Experiment' if self.spatial else ' · Background Experiment' if self.background else ' · Experimental'));self.resize(850,650)
        self.settings=QSettings('ReworkVision','DLRuntime');self.q=queue.Queue();self.stop=threading.Event();self.thread=None;self.stage='';self.result=None;self.output_folder=None;self.inputs=[];self.ed={};self.start_time=0
        l=QVBoxLayout(self);note=QLabel('Experimental only. XGBoost and its default recipe stay unchanged.\nUse approved local images and trusted weights. No automatic downloads.');note.setWordWrap(True);l.addWidget(note);self.form=QFormLayout();l.addLayout(self.form)
        dev_python,dev_default=dl_jobs.development_python(self.settings.value('python','')) if mode=='train' else (dl_jobs.default_python(self.settings.value('python','')),'cpu')
        self.path('python',tr('Python executable'),'file',dev_python)
        if mode in ('train','evaluate','benchmark'):self.path('manifest',tr('Audited manifest folder'),'dir',dl_jobs.default_manifest(self.settings,parent.paths.get('exports')))
        if mode=='train':
            self.path('weights','ResNet18 weights (.pth)','file',dl_jobs.default_weights(self.settings.value('weights',''),self.ed['python'].text()));self.resume=QCheckBox('Resume existing checkpoint folder (same inputs and settings)');self.form.addRow(self.resume);self.inputs.append(self.resume);self.path('checkpoint','Checkpoint folder','dir','');self.path('output',tr('Output parent folder'),'dir',ws.output('02_Models' if mode=='train' else '05_Validation' if mode in ('benchmark','evaluate') else '06_Inspection/Hybrid_Shadow',self.settings.value('output',parent.paths.get('exports'))))
        else:self.path('model','DL model folder','dir',self.settings.value('bg_model' if self.background else 'model',''))
        if self.background and mode=='train':
            import bg_preprocess as bg
            self.preset=QComboBox();self.preset.addItems(list(bg.PRESETS));self.preset.setCurrentText('BG-03');self.form.addRow('Background experiment',self.preset);self.inputs.append(self.preset);self.margin=self.spin('Edge protection margin (native px)',32,0,256,'Keep original pixels within this distance outside the nominal body. BG-03 / BG-06 only.');self.bgpad=QComboBox();self.bgpad.addItems(['reflect','replicate']);self.form.addRow('BG-06 padding',self.bgpad);self.inputs.append(self.bgpad);self.preset.setToolTip('BG-00 original; BG-01 contrast; BG-02 hard mask; BG-03 protected mask; BG-04 reflect; BG-05 existing replicate control; BG-06 protected + selected padding.')
        if mode=='benchmark':
            self.form.addRow('Dataset split',QLabel('Validation only — no Testing scoring'))
            if self.background:self.path('baseline_benchmark','Previous BG-03 benchmark folder' if self.spatial else 'Optional previous benchmark folder','dir','')
            else:self.path('reference','Optional PatchCore scores.csv','file','')
            self.path('normal_folder','Optional independent OK calibration folder','dir','');self.path('output',tr('Output parent folder'),'dir',ws.output('02_Models' if mode=='train' else '05_Validation' if mode in ('benchmark','evaluate') else '06_Inspection/Hybrid_Shadow',self.settings.value('output',parent.paths.get('exports'))))
        if mode=='evaluate':
            self.split=QComboBox();self.split.addItems(['validation','testing']);self.form.addRow('Dataset split',self.split);self.inputs.append(self.split);self.path('baseline','Optional XGBoost report CSV','file','');self.path('output',tr('Output parent folder'),'dir',ws.output('02_Models' if mode=='train' else '05_Validation' if mode in ('benchmark','evaluate') else '06_Inspection/Hybrid_Shadow',self.settings.value('output',parent.paths.get('exports'))))
        if mode in ('inspect','diagnose'):self.path('folder','Image folder (direct only)','dir','');self.path('output',tr('Output parent folder'),'dir',ws.output('02_Models' if mode=='train' else '05_Validation' if mode in ('benchmark','evaluate') else '06_Inspection/Hybrid_Shadow',self.settings.value('output',parent.paths.get('exports'))))
        if mode=='diagnose':
            self.path('reference','Optional PatchCore scores.csv','file','');self.ids=QLineEdit();self.ids.setPlaceholderText('Cell IDs separated by spaces or commas (optional)');self.form.addRow('Cell ID filter',self.ids);self.inputs.append(self.ids)
        if mode=='calibrate':self.path('report','Completed validation evaluation.json','file','');self.low=self.decimal('Normal threshold',0.2,0,2,.01,'Distance below this is OK Candidate. Choose with validation, never tune on test.');self.high=self.decimal('High NG threshold',0.8,0,2,.01,'Distance at or above this is High NG Candidate. DL distance is not XGBoost probability.')
        if mode!='calibrate':
            self.device=QComboBox();self.device.addItems(['cpu','auto','cuda']);self.device.setCurrentText(dev_default);self.form.addRow(tr('Compute device'),self.device);self.inputs.append(self.device)
            r=defaults(dev_default);self.threads=self.spin('CPU threads',r['threads'],1,r['thread_max'],'Hardware-aware default and logical processor limit.');self.batch=self.spin('Patch batch size',r['batch'],1,r['batch_max'],'RAM-aware default. Memory guard can split batches; no patch is omitted.');self.device.currentTextChanged.connect(self.apply_device_defaults)
        if mode=='train':self.candidates=self.spin('Candidate limit / orientation / ROI',2048,128,8192,'Bounded random-priority reservoir; larger pools retain more diversity.');self.limit=self.spin('Bank limit / orientation / ROI',512,16,2048,'Maximum selected vectors per group. 384 float32 values per vector.');self.ratio=self.decimal('Coreset fraction of retained pool',.1,.01,1,.01,'Projected greedy selection from bounded pool, not from all observed features.')
        self.status=QLabel(tr('Ready'));self.status.setWordWrap(True);l.addWidget(self.status);self.progress=QProgressBar();self.progress.setRange(0,100);self.progress.setValue(0);l.addWidget(self.progress);self.output=QPlainTextEdit();self.output.setReadOnly(True);l.addWidget(self.output,1)
        r=QHBoxLayout();self.run=QPushButton({'benchmark':'Run Scoring Benchmark','train':'Start / Resume Training','evaluate':'Run Evaluation','inspect':'Run Experimental Inspection','diagnose':'Run Anomaly Diagnostics','calibrate':'Freeze Validation Thresholds'}[mode]);self.run.clicked.connect(self.begin);r.addWidget(self.run);self.cancel=QPushButton('Pause / Cancel');self.cancel.setEnabled(False);self.cancel.clicked.connect(self.stop.set);r.addWidget(self.cancel);self.open=QPushButton(tr('Open Result Folder'));self.open.setEnabled(False);self.open.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_folder))));r.addWidget(self.open);
        if mode=='diagnose':
            self.view=QPushButton('View Heatmaps / ROI Scores');self.view.setEnabled(False);self.view.clicked.connect(lambda:DiagnosticViewer(self,self.output_folder).exec());r.addWidget(self.view)
        if mode=='benchmark':
            self.view=QPushButton('View Benchmark');self.view.setEnabled(False);self.view.clicked.connect(lambda:BenchmarkViewer(self,self.output_folder).exec());r.addWidget(self.view)
        l.addLayout(r);self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
    def apply_device_defaults(self,device):
        r=defaults(device);self.threads.setRange(1,r['thread_max']);self.batch.setRange(1,r['batch_max']);self.threads.setValue(r['threads']);self.batch.setValue(r['batch'])
    def path(self,k,label,kind,default):
        e=QLineEdit(str(default or ''));b=QPushButton(tr('Browse…'));row=QHBoxLayout();row.addWidget(e);row.addWidget(b);self.form.addRow(label,row);self.ed[k]=e;self.inputs.extend([e,b]);b.clicked.connect(lambda _,e=e,kind=kind:self.browse(e,kind))
    def browse(self,e,kind):
        p=QFileDialog.getExistingDirectory(self,'Choose folder',e.text()) if kind=='dir' else QFileDialog.getOpenFileName(self,'Choose file',e.text())[0]
        if p:e.setText(p)
    def spin(self,label,v,lo,hi,help):
        w=QSpinBox();w.setRange(lo,hi);w.setValue(v);return self.control(label,w,help)
    def decimal(self,label,v,lo,hi,step,help):
        w=QDoubleSpinBox();w.setDecimals(4);w.setRange(lo,hi);w.setSingleStep(step);w.setValue(v);return self.control(label,w,help)
    def control(self,label,w,help):
        w.setToolTip(help);b=QPushButton('?');b.setFixedWidth(28);b.setToolTip(help);b.clicked.connect(lambda _,text=help:QMessageBox.information(self,label,text));r=QHBoxLayout();r.addWidget(w);r.addWidget(b);self.form.addRow(label,r);self.inputs.append(w);return w
    def begin(self):
        if self.thread and self.thread.is_alive():return
        p={k:e.text().strip() for k,e in self.ed.items()};mode=self.mode
        try:
            if not Path(p['python']).is_file():raise ValueError('Choose DL Python executable; run setup_dl_cpu.bat if needed')
            job={'action':('spatial_benchmark' if self.spatial else 'bg_'+mode if self.background else mode)};opt={}
            if mode!='calibrate':opt=dict(threads=self.threads.value(),batch=self.batch.value(),device=self.device.currentText());job['opt']=opt
            for k in ('manifest','weights','model','folder','report'):
                if k in p:
                    if not p[k] or not Path(p[k]).exists():raise ValueError('Choose valid '+k)
                    job[k]=p[k]
            if mode=='benchmark':
                missing=[n for n in ('model.json','banks.npz','resnet18.pth') if not Path(p['model'],n).is_file()]
                if missing:raise ValueError('Incomplete DL model: '+', '.join(missing))
                if p.get('reference') and (not Path(p['reference']).is_file() or not Path(p['reference']).with_name('evaluation.json').is_file()):raise ValueError('Reference requires scores.csv and evaluation.json in the same folder.')
            if mode in ('train','evaluate','benchmark'):
                import json
                root=Path(p['manifest']);missing=[n for n in ('audit.json','sources.jsonl','patches.jsonl') if not (root/n).is_file()]
                if missing:raise ValueError('Incomplete manifest: '+', '.join(missing)+'. Run Dataset Audit & Generate Manifest first.')
                if json.loads((root/'audit.json').read_text(encoding='utf-8')).get('status')!='complete':raise ValueError('Manifest audit is not complete.')
            if mode=='train':
                if self.background:
                    import bg_preprocess as bg
                    preset=self.preset.currentText();job['preprocessing']=bg.config(preset,self.margin.value(),self.bgpad.currentText() if preset=='BG-06' else None)
                opt.update(candidates=self.candidates.value(),limit=self.limit.value(),ratio=self.ratio.value());job['resume']=self.resume.isChecked()
                if job['resume']:
                    if not p['checkpoint'] or not Path(p['checkpoint'],'training_checkpoint.npz').is_file():raise ValueError('Choose checkpoint folder')
                    job['output']=p['checkpoint']
                else:
                    if not p['output']:raise ValueError('Choose output parent')
                    job['output']=fresh(p['output'],'PatchCore_BG_'+self.preset.currentText() if self.background else 'PatchCore')
                if QMessageBox.question(self,'Experimental training','Use these weights and audited Training OK images? Existing XGBoost stays unchanged.')!=QMessageBox.StandardButton.Yes:return
            elif mode=='calibrate':
                job.update(low=self.low.value(),high=self.high.value())
                if QMessageBox.question(self,'Freeze thresholds','Freeze these thresholds for this model version? Only validation reports are accepted; test data must never be used to tune them.')!=QMessageBox.StandardButton.Yes:return
            else:
                if not p['output']:raise ValueError('Choose output parent')
                job['output']=fresh(p['output'],'DL_spatial_benchmark' if self.spatial else 'DL_BG_benchmark' if self.background else 'DL_'+mode)
                if mode=='diagnose':
                    job.update(reference=p['reference'],cell_ids=self.ids.text())
                if mode=='benchmark':
                    job.update(reference=p.get('reference',''),normal_folder=p['normal_folder'])
                    if self.background:job['baseline_benchmark']=p.get('baseline_benchmark','')
                    if self.spatial and not p.get('baseline_benchmark'):raise ValueError('Choose previous BG-03 benchmark folder for control reproduction.')
                    if p['normal_folder'] and QMessageBox.question(self,'Independent OK calibration','Confirm this folder contains only manually verified OK images, independent of all Training, Validation and Testing data.')!=QMessageBox.StandardButton.Yes:return
                if mode=='evaluate':
                    job['split']=self.split.currentText()
                    if p['baseline']:job['baseline']=p['baseline']
            self.output_folder=job.get('output',p.get('model'))
        except Exception as e:QMessageBox.warning(self,'DL settings',str(e));return
        for k in ('python','manifest','weights','model','output'):
            if p.get(k):self.settings.setValue('bg_model' if self.background and k=='model' else k,p[k])
        self.stop.clear();self.stage='Starting isolated worker…';self.start_time=time.monotonic();self.stage_start=self.start_time;self.stage_name='';self.progress.setRange(0,0);self.run.setEnabled(False);self.cancel.setEnabled(True);self.open.setEnabled(False);self.output.clear()
        if mode in ('diagnose','benchmark'):self.view.setEnabled(False)
        for w in self.inputs:w.setEnabled(False)
        def work():
            try:r=dl_jobs.run(p['python'],job,lambda s:setattr(self,'stage',s),self.stop.is_set)
            except Exception as e:r=dict(status='failed',error=str(e))
            self.q.put(r)
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();self.timer.start(250)
    def poll(self):
        elapsed=time.monotonic()-self.start_time;msg=f'{self.stage} · elapsed {elapsed:.1f}s'
        m=re.search(r'^(.*?)\s+(\d+)/(\d+)',self.stage)
        if m:
            stage,a,b=m.group(1),int(m.group(2)),int(m.group(3))
            if stage!=self.stage_name:self.stage_name=stage;self.stage_start=time.monotonic()
            self.progress.setRange(0,max(1,b));self.progress.setValue(a)
            if a>0 and a<b:msg+=f' · stage ETA ~{(time.monotonic()-self.stage_start)*(b-a)/a:.0f}s'
        else:self.progress.setRange(0,0)
        self.status.setText(msg)
        try:r=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.progress.setRange(0,100);self.progress.setValue(100 if r.get('status')=='complete' else 0);self.status.setText(str(r.get('status','unknown')).upper());self.output.setPlainText(json.dumps(r,indent=2,ensure_ascii=False));self.run.setEnabled(True);self.cancel.setEnabled(False);self.open.setEnabled(bool(self.output_folder and Path(self.output_folder).is_dir()))
        for w in self.inputs:w.setEnabled(True)
        if self.mode=='diagnose':self.view.setEnabled(bool(self.output_folder and list(Path(self.output_folder).glob('[0-9]*.json'))))
        if self.mode=='benchmark':self.view.setEnabled(r.get('status')=='complete' and Path(self.output_folder,'benchmark.json').is_file())
        if self.mode=='train' and r.get('status')=='complete':
            self.settings.setValue('bg_model' if self.background else 'model',str(self.output_folder))
            try:
                w=ws.active()
                if w:ws.provenance(w,'patchcore_training',self.output_folder,self.ed['manifest'].text())
            except Exception as e:self.output.appendPlainText('Workspace: '+str(e))
    def reject(self):
        if self.thread and self.thread.is_alive():self.stop.set();return
        super().reject()
class Manager(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle('Deep Learning Model Manager · Experimental');self.resize(850,600);self.settings=QSettings('ReworkVision','DLRuntime');l=QVBoxLayout(self);l.addWidget(QLabel('Independent DL package. No changes to protected .vision baseline.'));self.path=QLineEdit(self.settings.value('model',''));l.addWidget(self.path);row=QHBoxLayout();l.addLayout(row)
        for name,fn in [('Open / Inspect',self.browse),('Export ZIP',self.export),('Import ZIP',self.import_model)]:b=QPushButton(name);b.clicked.connect(fn);row.addWidget(b)
        self.out=QPlainTextEdit();self.out.setReadOnly(True);l.addWidget(self.out);b=QPushButton(tr('Close'));b.clicked.connect(self.reject);l.addWidget(b)
    def show_doc(self):
        d=dl_model_store.inspect(self.path.text());d['training_cells_count']=len(d.pop('training_cells',[]));d['training_hashes_count']=len(d.pop('training_hashes',[]));self.out.setPlainText(json.dumps(d,indent=2));self.settings.setValue('model',self.path.text())
    def browse(self):
        p=QFileDialog.getExistingDirectory(self,'Choose model folder',self.path.text());
        if p:
            self.path.setText(p)
            try:self.show_doc()
            except Exception as e:QMessageBox.warning(self,'Model',str(e))
    def export(self):
        p,_=QFileDialog.getSaveFileName(self,'Export model package','PatchCore.zip','ZIP (*.zip)')
        if p:
            try:dl_model_store.export(self.path.text(),p);self.out.appendPlainText('Exported '+p)
            except Exception as e:QMessageBox.warning(self,'Export',str(e))
    def import_model(self):
        p,_=QFileDialog.getOpenFileName(self,'Import model package','','ZIP (*.zip)')
        if not p:return
        root=QFileDialog.getExistingDirectory(self,'Choose destination parent')
        if root:
            try:self.path.setText(str(dl_model_store.import_package(p,fresh(root,'PatchCore_import'))));self.show_doc()
            except Exception as e:QMessageBox.warning(self,'Import',str(e))

class DiagnosticViewer(QDialog):
    def __init__(self,parent,folder):
        super().__init__(parent);self.setWindowTitle('PatchCore Anomaly Details · Experimental');self.resize(1200,780);self.folder=Path(folder);self.docs=sorted(self.folder.glob('[0-9]*.json'));self.pix=QPixmap();l=QVBoxLayout(self)
        self.select=QComboBox();self.select.addItems([p.stem for p in self.docs]);l.addWidget(self.select);self.info=QLabel();self.info.setWordWrap(True);l.addWidget(self.info)
        self.scroll=QScrollArea();self.image=QLabel();self.image.setAlignment(Qt.AlignmentFlag.AlignCenter);self.scroll.setWidget(self.image);l.addWidget(self.scroll,1)
        row=QHBoxLayout();self.zoom=QComboBox();self.zoom.addItems(['Fit width','50%','100%','150%','200%']);row.addWidget(QLabel('Display zoom'));row.addWidget(self.zoom);self.colors=QComboBox();self.colors.addItems(['Fixed 0–2','Adaptive P5–P99']);row.addWidget(self.colors);self.annotate=QPushButton('Record defect box…');row.addWidget(self.annotate);self.annotate.clicked.connect(self.record_box);row.addStretch();l.addLayout(row)
        self.table=QTableWidget(0,6);self.table.setHorizontalHeaderLabels(['ROI','MAX','Top 1% mean','P99','Mean','Features']);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);self.table.setMaximumHeight(245);l.addWidget(self.table)
        l.addWidget(QLabel('Fixed L2 distance scale 0–2. Cross marks approximate maximum feature cell. Not a pixel-level defect mask.'))
        self.select.currentIndexChanged.connect(self.load);self.zoom.currentIndexChanged.connect(self.render);self.colors.currentIndexChanged.connect(lambda:self.load(self.select.currentIndex()));self.load(0)
    def load(self,i):
        if not 0<=i<len(self.docs):return
        try:
            d=json.loads(self.docs[i].read_text(encoding='utf-8'));self.info.setText(f"{d['cell_id']} | {d['orientation']} | MAX {d['score']:.6f} | Highest ROI: {d['worst_roi']} | Reference: {d.get('reference_score')} | Delta: {d.get('reference_delta')}")
            self.current_doc=d;name=d.get('adaptive_overlay') if self.colors.currentIndex()==1 else d['overlay'];name=name or d['overlay'];self.pix=QPixmap(str(self.folder/Path(name).name));self.render();self.table.setRowCount(len(d['roi_scores']))
            for i,(g,v) in enumerate(d['roi_scores'].items()):
                for j,x in enumerate([g,*[f'{v[k]:.6f}' for k in ('max','top1pct_mean','p99','mean')],str(v['feature_count'])]):self.table.setItem(i,j,QTableWidgetItem(x))
        except Exception as e:QMessageBox.warning(self,'Diagnostic report',str(e))
    def record_box(self):
        d=getattr(self,'current_doc',None)
        if not d or not d.get('native_width'):
            QMessageBox.information(self,'Annotation','Run diagnostics in 2.14.2 first.');return
        box,ok=QInputDialog.getText(self,'Record defect box','Original image pixel coordinates: x1,y1,x2,y2 (exclusive end). Use actual defect location, not heatmap.');
        if not ok:return
        try:
            x1,y1,x2,y2=map(int,box.split(','));assert 0<=x1<x2<=d['native_width'] and 0<=y1<y2<=d['native_height']
            hx,hy=d['hotspot_native'];p=self.folder/'defect_annotations.json';records=json.loads(p.read_text(encoding='utf-8')) if p.exists() else []
            records.append(dict(sha256=d['sha256'],cell_id=d['cell_id'],orientation=d['orientation'],box=[x1,y1,x2,y2],hotspot=[hx,hy],max_in_box=x1<=hx<x2 and y1<=hy<y2));tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(records,indent=2),encoding='utf-8');tmp.replace(p)
            QMessageBox.information(self,'Annotation saved','MAX hotspot '+('inside' if records[-1]['max_in_box'] else 'outside')+' annotated box. Approximate feature-grid location only.')
        except Exception as exc:QMessageBox.warning(self,'Annotation','Invalid coordinates or write error: '+str(exc))
    def render(self,*_):
        if self.pix.isNull():return
        z=self.zoom.currentText();width=max(100,self.scroll.viewport().width()-10) if z=='Fit width' else int(self.pix.width()*int(z.rstrip('%'))/100)
        p=self.pix.scaledToWidth(width,Qt.TransformationMode.SmoothTransformation);self.image.setPixmap(p);self.image.resize(p.size())
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'zoom') and self.zoom.currentText()=='Fit width':self.render()

class BenchmarkViewer(QDialog):
    def __init__(self,parent,folder):
        super().__init__(parent);import csv
        from PySide6.QtWidgets import QSlider
        self.setWindowTitle('PatchCore Scoring Benchmark · Validation only');self.resize(1050,720);root=Path(folder)
        self.report=json.loads((root/'benchmark.json').read_text(encoding='utf-8'))
        def read(name):
            with (root/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
        self.metrics=read('benchmark_metrics.csv');self.sweeps=read('threshold_sweep.csv');self.scores=read('benchmark_scores.csv')
        l=QVBoxLayout(self);note=QLabel('Experimental only · Flagged = manual review or NG candidate. Thresholds are not saved to the model.');note.setWordWrap(True);l.addWidget(note)
        self.info=QLabel(f"Images: {self.report['images']} | OK: {self.report['ok']} | NG: {self.report['ng']} | Reference: {self.report['reference_status']}");self.info.setWordWrap(True);l.addWidget(self.info)
        if 'preprocessing' in self.report:
            d=self.report['orientation_exploration'];extra=QLabel(f"{self.report['preprocessing']}\nExploratory TOP/BOTTOM: {d['methods']['TOP']['method']} / {d['methods']['BOTTOM']['method']} | OK accepted: {d['ok_accepted']} ({d['ok_acceptance']:.1%}) | flagged: {d['flagged_images']} | zero observed misses. Not frozen.");extra.setWordWrap(True);l.addWidget(extra)
        form=QFormLayout();l.addLayout(form);self.scope=QComboBox();self.scope.addItems(list(dict.fromkeys(r['scope'] for r in self.metrics)));form.addRow(tr('Orientation'),self.scope)
        self.table=QTableWidget(0,7);self.table.setHorizontalHeaderLabels(['Method','ROC-AUC','Zero-miss threshold','NG capture','OK accepted','OK flagged','Review rate']);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers);l.addWidget(self.table,1)
        self.method=QComboBox();self.method.addItems(list(dict.fromkeys(r['method'] for r in self.metrics)));form.addRow('Score method',self.method)
        self.slider=QSlider(Qt.Orientation.Horizontal);l.addWidget(self.slider);self.operating=QLabel();self.operating.setWordWrap(True);l.addWidget(self.operating)
        self.distribution=QPlainTextEdit();self.distribution.setReadOnly(True);self.distribution.setMaximumHeight(200);l.addWidget(self.distribution)
        self.scope.currentIndexChanged.connect(self.refresh);self.method.currentIndexChanged.connect(self.refresh);self.slider.valueChanged.connect(self.show_threshold);self.refresh()
    def refresh(self,*_):
        scope=self.scope.currentText();key=self.method.currentText();rows=[r for r in self.metrics if r['scope']==scope];self.table.setRowCount(len(rows))
        for i,r in enumerate(rows):
            vals=[r['method'],f"{float(r['auc']):.4f}",f"{float(r['threshold']):.9f}",f"{float(r['ng_capture']):.1%}",r['ok_accepted'],r['ok_flagged'],f"{float(r['review_rate']):.1%}"]
            for j,v in enumerate(vals):self.table.setItem(i,j,QTableWidgetItem(v))
        self.active=[r for r in self.sweeps if r['scope']==scope and r['method']==key];self.slider.blockSignals(True);self.slider.setRange(0,max(0,len(self.active)-1));self.slider.setValue(max((i for i,r in enumerate(self.active) if int(r['underkill'])==0),default=0));self.slider.blockSignals(False);self.show_threshold()
        rs=[r for r in self.scores if scope=='ALL' or r['orientation']==scope];vals=[float(r[key]) for r in rs];lo,hi=min(vals),max(vals);width=max((hi-lo)/12,1e-12);lines=['Score distribution (counts; identical bins for both labels)','Range                  OK    NG']
        for i in range(12):
            counts=[sum(r['actual']==label and min(11,int((float(r[key])-lo)/width))==i for r in rs) for label in ('OK','NG')];lines.append(f'{lo+i*width:.5f}–{lo+(i+1)*width:.5f}   {counts[0]:4d}  {counts[1]:4d}')
        self.distribution.setPlainText('\n'.join(lines))
    def show_threshold(self,*_):
        if not self.active:return
        r=self.active[self.slider.value()];self.operating.setText(f"Threshold: {float(r['threshold']):.12g} | Underkill: {r['underkill']} | NG capture: {float(r['ng_capture']):.1%} | OK accepted: {r['ok_accepted']} | OK flagged: {r['ok_flagged']} | Total review: {r['flagged_images']} ({float(r['review_rate']):.1%})")
