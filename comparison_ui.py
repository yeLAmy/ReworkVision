import workspace364 as ws
"""Phase 3.4: isolated validation comparison workspace."""
import json,threading,queue,re,time
import comparison_checkpoint as cp
from pathlib import Path
from datetime import datetime
from PySide6.QtCore import QSettings,QTimer,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog,QVBoxLayout,QFormLayout,QHBoxLayout,QLabel,QLineEdit,QPushButton,QFileDialog,QComboBox,QSpinBox,QCheckBox,QPlainTextEdit,QMessageBox,QProgressBar,QScrollArea,QWidget
from language_ui import tr
from hardware_ui import defaults
import dl_jobs
from weight_resources36 import find as find_teacher
from comparison34 import run_ml

class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.parent_window=parent;self.setWindowTitle(tr('ML / DL Validation Comparison…'));self.resize(1000,min(920,self.screen().availableGeometry().height()-40));self.settings=QSettings('ReworkVision','Comparison34');dl=QSettings('ReworkVision','DLRuntime');self.stop=threading.Event();self.q=queue.Queue();self.thread=None;self.out=None;self.resume_folder=None;self.stage='Ready';self.started=None;self.elapsed_base=0;self.stage_times={};self.stage_key=None;self.progress_plan=[];self.progress_count={};self.progress_lock=threading.Lock();self.exit_after=False;self.controls=[];self.ed={};l=QVBoxLayout(self)
        note=QLabel(tr('Validation only. XGBoost unchanged. TOP/BOTTOM PatchCore banks are reused. EfficientAD uses an ROI-adapted Teacher / Student / Autoencoder; no held-out Test scoring.'));note.setWordWrap(True);l.addWidget(note);scroll=QScrollArea();scroll.setWidgetResizable(True);form_widget=QWidget();self.form=QFormLayout(form_widget);scroll.setWidget(form_widget);l.addWidget(scroll,3)
        exports=parent.paths.get('exports');py,device=dl_jobs.development_python(dl.value('python',''));device='cuda' if device=='auto' and defaults('cuda')['kind']=='cuda' else 'cpu';py=py if device=='cuda' else dl_jobs.default_python(dl.value('python',''));manifest=dl_jobs.default_manifest(dl,exports)
        queues=sorted(Path(exports).glob('ExperimentQueue_*'),key=lambda p:p.stat().st_mtime,reverse=True) if exports and Path(exports).is_dir() else []
        latest=next((str(p) for p in queues if (p/'queue_summary.json').is_file()),'')
        self.form.addRow(tr('Active primary recipe'),QLabel(str((parent.recipe_doc or {}).get('name','No recipe'))))
        self.path('manifest','Audited manifest folder',ws.portable('manifest',self.settings.value('manifest',manifest)),False);self.path('queue','Completed MS / MB experiment folder',ws.portable('queue',self.settings.value('queue',latest)),False);self.path('python','Python executable',py if device=='cuda' else (self.settings.value('python',py) if Path(self.settings.value('python',py)).is_file() and 'dl_cuda' not in self.settings.value('python',py) else py),True);self.path('weights','ResNet18 weights',self.settings.value('weights',dl_jobs.default_weights(dl.value('weights',''),py)) if Path(self.settings.value('weights','')).is_file() else dl_jobs.default_weights(dl.value('weights',''),py),True)
        self.path('small','EfficientAD small pretrained teacher',find_teacher('small',self.settings.value('small',''),py),True);self.path('medium','EfficientAD medium pretrained teacher',find_teacher('medium',self.settings.value('medium',''),py),True);self.path('penalty','External penalty images (optional)',self.settings.value('penalty',''),False);self.path('output','Output parent folder',ws.output('04_Experiments',self.settings.value('output',exports)),False)
        link=QPushButton(tr('Open official Anomalib teacher weights download'));link.clicked.connect(lambda:QDesktopServices.openUrl(QUrl('https://github.com/open-edge-platform/anomalib/releases/download/efficientad_pretrained_weights/efficientad_pretrained_weights.zip')));self.form.addRow(link)
        self.device=QComboBox();self.device.addItems(['cpu','auto','cuda']);self.device.setCurrentText(self.settings.value('compute_device',device) if device=='cuda' else 'cpu');self.form.addRow(tr('Compute device'),self.device);self.controls.append(self.device);r=defaults(self.device.currentText());self.threads=self.spin('CPU threads',r['threads'],1,r['thread_max']);self.batch=self.spin('Patch batch',r['batch'],1,r['batch_max']);self.eval_device=QComboBox();self.eval_device.addItems(['cpu','auto','cuda']);self.eval_device.setCurrentText(self.settings.value('eval_device',device) if device=='cuda' else 'cpu');self.form.addRow(tr('Validation inference device'),self.eval_device);self.controls.append(self.eval_device);self.steps=self.spin('Optimizer steps per EA model',int(self.settings.value('steps',5000)),1,100000);self.threads.setValue(int(self.settings.value('threads',r['threads'])));self.batch.setValue(int(self.settings.value('batch',r['batch'])));self.device.currentTextChanged.connect(self.apply_device)
        self.variants={}
        for p,label in [('EA-00','Small / 256px'),('EA-01','Small / 128px'),('EA-02','Medium / 256px'),('EA-03','Medium / 128px')]:
            c=QCheckBox(p+' — '+label);c.setChecked(p in self.settings.value('variants',['EA-00','EA-01','EA-02','EA-03']));self.variants[p]=c;self.form.addRow(c);self.controls.append(c)
        info=QLabel(tr('EA training batch is capped at 2 for all variants for comparable sample counts. With no external penalty directory, the run is explicitly labeled no-penalty ROI adaptation. Select approved external non-cell images only.'));info.setWordWrap(True);l.addWidget(info)
        self.status=QLabel(tr('Ready'));l.addWidget(self.status)
        self.overall=QProgressBar();self.overall.setRange(0,1000);self.overall.setFormat(tr('Overall work units')+' · %p%');l.addWidget(self.overall)
        self.current=QProgressBar();self.current.setRange(0,1);self.current.setFormat(tr('Current stage')+' · %v / %m');l.addWidget(self.current)
        self.clock=QLabel();self.clock.setWordWrap(True);l.addWidget(self.clock)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumHeight(105);l.addWidget(self.log,1)
        r=QHBoxLayout();l.addLayout(r);self.start=QPushButton(tr('Run Validation Comparison'));self.cancel=QPushButton(tr('Pause'));self.resume=QPushButton(tr('Resume Existing Run'));self.new=QPushButton(tr('New Run'));self.new.clicked.connect(lambda:self.start.setText(tr('Run Validation Comparison')));self.new.setEnabled(False);self.exit=QPushButton(tr('Save & Exit'));self.open=QPushButton(tr('Open Result Folder'));self.cancel.setEnabled(False);self.exit.setEnabled(False);self.open.setEnabled(False)
        for b in (self.start,self.cancel,self.resume,self.new,self.exit,self.open):r.addWidget(b)
        self.start.clicked.connect(self.start_or_resume);self.cancel.clicked.connect(self.pause);self.resume.clicked.connect(self.choose_resume);self.exit.clicked.connect(self.save_exit);self.open.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out))));self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
    def pause(self):
        self.stop.set();self.cancel.setEnabled(False);self.status.setText(tr('Pause requested; saving checkpoint…'))
    def save_exit(self):
        self.exit_after=True;self.pause()
    def start_or_resume(self):
        if self.start.text()==tr('Resume') and self.out is not None:
            self.restore(self.out)
        else:self.begin()
    def choose_resume(self):
        folder=QFileDialog.getExistingDirectory(self,tr('Resume Existing Run'),str(self.out or self.ed['output'].text()))
        if folder:self.restore(Path(folder))
    def restore(self,folder):
        try:
            d=cp.read(Path(folder)/'resume_config.json')
            if d['schema']!=1:raise ValueError('Unsupported checkpoint version')
            for k,v in d['paths'].items():self.ed[k].setText(v)
            self.device.setCurrentText(d['opt']['device']);self.threads.setValue(d['opt']['threads']);self.batch.setValue(d['opt']['batch']);self.eval_device.setCurrentText(d['eval_device']);self.steps.setValue(d['steps'])
            for k,w in self.variants.items():w.setChecked(k in d['presets'])
            self.resume_folder=Path(folder);self.begin()
        except Exception as exc:QMessageBox.warning(self,tr('Settings'),str(exc))
    def on_progress(self,s):
        with self.progress_lock:
            self.stage=s
            match=re.match(r'(.+?) (\d+)/(\d+)',s)
            if match:
                key=match[1];n,total=int(match[2]),int(match[3]);self.progress_count[key]=(n,total);self.stage_key=key
                if key in self.progress_plan:
                    for previous in self.progress_plan[:self.progress_plan.index(key)]:
                        a,b=self.progress_count.get(previous,(0,1));self.progress_count[previous]=(b,b)
                # Stage durations for ETA; only estimate from measured work in current stage.
                now=time.monotonic();self.stage_times.setdefault(key,(now,n))
    def elapsed(self):return self.elapsed_base+(time.monotonic()-self.started if self.started is not None else 0)
    def update_progress(self):
        with self.progress_lock:
            stage=self.stage;key=self.stage_key;counts=dict(self.progress_count);times=dict(self.stage_times)
        self.status.setText(tr('Pause requested; saving checkpoint…') if self.stop.is_set() else stage)
        if key in counts:
            n,total=counts[key];self.current.setRange(0,max(1,total));self.current.setValue(n)
        # Each planned stage contributes equally; this is not percentage of wall-clock time.
        frac=sum(min(1,counts.get(k,(0,1))[0]/max(1,counts.get(k,(0,1))[1])) for k in self.progress_plan)/max(1,len(self.progress_plan));self.overall.setValue(int(frac*1000))
        def fmt(v):return time.strftime('%H:%M:%S',time.gmtime(max(0,int(v))))
        eta='—'
        if key in times and key in counts:
            start,initial=times[key];n,total=counts[key]
            if n>initial:eta=fmt((time.monotonic()-start)*(total-n)/(n-initial))
        self.clock.setText(tr('Session elapsed')+': '+fmt(self.elapsed())+'  |  '+tr('Current stage ETA')+': '+eta+'  |  '+tr('Overall is stage-weighted, not time-weighted'))
    def path(self,k,label,value,file):
        w=QLineEdit(str(value or ''));b=QPushButton(tr('Browse…'));r=QHBoxLayout();r.addWidget(w);r.addWidget(b);self.form.addRow(tr(label),r);self.ed[k]=w;self.controls.extend((w,b))
        def choose():
            v=QFileDialog.getOpenFileName(self,tr(label),w.text())[0] if file else QFileDialog.getExistingDirectory(self,tr(label),w.text())
            if v:w.setText(v)
        b.clicked.connect(choose)
    def spin(self,label,value,low,high):
        w=QSpinBox();w.setRange(low,high);w.setValue(value);self.form.addRow(tr(label),w);self.controls.append(w);return w
    def apply_device(self,d):
        r=defaults(d);self.threads.setRange(1,r['thread_max']);self.batch.setRange(1,r['batch_max']);self.threads.setValue(r['threads']);self.batch.setValue(r['batch'])
    def begin(self):
        p={k:w.text().strip() for k,w in self.ed.items()};variants=[k for k,w in self.variants.items() if w.isChecked()]
        try:
            if not dl_jobs.complete_manifest(p['manifest']) or not Path(p['queue'],'queue_summary.json').is_file() or not p['output'] or not all(Path(p[k]).is_file() for k in ('python','weights')) or not variants:raise ValueError('Select complete manifest, queue, runtime, weights and EA variants')
            for k,required in [('small',any(v in ('EA-00','EA-01') for v in variants)),('medium',any(v in ('EA-02','EA-03') for v in variants))]:
                if required and not Path(p[k]).is_file():raise ValueError('Select pretrained '+k+' teacher from official archive')
            if p['penalty'] and not Path(p['penalty']).is_dir():raise ValueError('Invalid external penalty folder')
            doc=self.parent_window.snapshot();self.out=self.resume_folder or Path(p['output'])/('Comparison341_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));opt=dict(threads=self.threads.value(),batch=self.batch.value(),device=self.device.currentText());job=dict(action='comparison34',manifest=p['manifest'],queue=p['queue'],weights=p['weights'],teachers={k:p[k] for k in ('small','medium') if p[k]},output=str(self.out),opt=opt,presets=variants,steps=self.steps.value(),penalty_dir=p['penalty'],eval_device=self.eval_device.currentText())
            if QMessageBox.question(self,tr('Shadow only'),tr('Confirm approved local data, Validation only, no automatic release. External penalty images must not contain training, validation or Test cells.'))!=QMessageBox.StandardButton.Yes:self.resume_folder=None;return
        except Exception as exc:self.resume_folder=None;QMessageBox.warning(self,'Settings',str(exc));return
        for k in p:self.settings.setValue(k,p[k])
        for k,v in dict(threads=opt['threads'],batch=opt['batch'],steps=job['steps'],compute_device=opt['device'],eval_device=job['eval_device'],variants=variants).items():self.settings.setValue(k,v)
        self.progress_plan=['XGBoost validation','XGBoost CPU speed probe','Orientation PatchCore validation','Orientation PatchCore CPU speed probe']+[v+' '+stage for v in variants for stage in ('teacher normalization','training','normal map calibration','validation','CPU speed probe')]+['Final comparison'];self.progress_count={};self.stage_times={};self.stage_key=None;self.started=time.monotonic();self.elapsed_base=0;self.exit_after=False;self.resume_folder=None;self.overall.setValue(0);self.current.setValue(0)
        self.settings.sync();self.stop.clear();self.stage='Starting';self.log.clear();self.start.setEnabled(False);self.cancel.setEnabled(True);self.resume.setEnabled(False);self.new.setEnabled(False);self.exit.setEnabled(True);self.open.setEnabled(False)
        for w in self.controls:w.setEnabled(False)
        def work():
            try:
                import recipe
                audit,mid,train,val=__import__('comparison34').manifest_inputs(p['manifest'])
                __import__('comparison34').validate_output(self.out,p['manifest'],audit)
                self.out.mkdir(parents=True,exist_ok=True)
                with cp.lock(self.out/'gui.lock'):
                    # Refuse to resume while an orphaned DL worker still owns the run.
                    with cp.lock(self.out/'worker.lock'):pass
                    identity=dict(schema=1,paths=p,opt=opt,presets=variants,steps=job['steps'],eval_device=job['eval_device'],recipe=recipe.digest(doc),manifest=mid,queue_hashes=cp.queue_hashes(p['queue']),weights=cp.digest(p['weights']),teachers={k:cp.digest(v) for k,v in job['teachers'].items()},python=cp.digest(p['python']),engine={n:cp.digest(Path(__file__).with_name(n)) for n in ('comparison34.py','comparison_checkpoint.py','efficient_ad.py','orientation_pc.py')})
                    cp.bind(self.out/'resume_config.json',identity)
                    run_ml(p['manifest'],self.out,doc,self.on_progress,self.stop.is_set)
                    r=dl_jobs.run(p['python'],job,self.on_progress,self.stop.is_set)
            except Exception as exc:r={'status':'paused' if isinstance(exc,InterruptedError) else 'failed','error':str(exc)}
            self.q.put(r)
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();self.timer.start(250)
    def poll(self):
        self.update_progress()
        try:r=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.elapsed_base=self.elapsed();self.started=None;self.status.setText(tr(r['status'].upper()));
        if r['status']=='complete':self.overall.setValue(1000);self.current.setValue(self.current.maximum())
        self.log.setPlainText(json.dumps(r,indent=2,ensure_ascii=False));self.start.setEnabled(True);self.start.setText(tr('Resume') if r['status'] in ('paused','failed') and (self.out/'resume_config.json').is_file() else tr('Run Validation Comparison'));self.cancel.setEnabled(False);self.resume.setEnabled(True);self.new.setEnabled(True);self.exit.setEnabled(False);self.open.setEnabled(self.out.is_dir());self.log.appendPlainText(str(self.out))
        for w in self.controls:w.setEnabled(True)
        if r['status']=='complete':
            try:ws.record_output('comparison',self.out,self.ed['manifest'].text())
            except Exception as e:self.log.appendPlainText('Workspace: '+str(e))
        if self.exit_after and r['status'] in ('paused','complete'):self.accept()
    def reject(self):
        if self.thread and self.thread.is_alive():self.save_exit();return
        super().reject()
    def closeEvent(self,event):
        if self.thread and self.thread.is_alive():self.save_exit();event.ignore();return
        super().closeEvent(event)
