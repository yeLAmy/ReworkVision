"""Machine-local profiles and isolated synthetic runtime benchmark."""
from language_ui import tr
import json,queue,threading
from pathlib import Path
from PySide6.QtCore import QSettings,QTimer
from PySide6.QtWidgets import QDialog,QVBoxLayout,QFormLayout,QHBoxLayout,QLabel,QComboBox,QCheckBox,QSpinBox,QPushButton,QLineEdit,QFileDialog,QPlainTextEdit,QMessageBox
import hardware_policy as hp

def settings():return QSettings('ReworkVision','AdaptiveHardware301')
def identity(h,kind):
    gpu='|'.join(f"{g['name']}:{g['total']}" for g in h['gpus']) if kind=='cuda' else ''
    return f"{h['cpu']}|{h['physical']}|{h['logical']}|{h['ram_total']//hp.GIB}|{gpu}"
def defaults(device='cpu'):
    h=hp.detect(gpu=device!='cpu');s=settings();kind='cuda' if device!='cpu' and h['gpus'] else 'cpu';r=hp.recommend(h,s.value('profile','Balanced'),kind);fingerprint=identity(h,kind)
    if s.value('fingerprint_'+kind,'')==fingerprint and not s.value('automatic_'+kind,True,type=bool):
        r['threads']=min(r['thread_max'],max(1,s.value('threads_'+kind,r['threads'],type=int)));r['batch']=min(r['batch_max'],max(1,s.value('batch_'+kind,r['batch'],type=int)))
    r.update(kind=kind,fingerprint=fingerprint);return r
class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle('Hardware & Performance');self.resize(760,640);self.s=settings();self.h=hp.detect(parent.paths.get('exports'),gpu=True);self.q=queue.Queue();self.busy=False;self.best=None;self.stop=threading.Event();self.stage="Ready"
        l=QVBoxLayout(self);f=QFormLayout();l.addLayout(f);h=self.h
        for k,v in [('CPU',h['cpu']),('Cores / logical',f"{h['physical']} / {h['logical']}"),('RAM available / total',f"{h['ram_available']/hp.GIB:.1f} / {h['ram_total']/hp.GIB:.1f} GiB"),('Commit used / limit',f"{h['commit_used']/hp.GIB:.1f} / {h['commit_limit']/hp.GIB:.1f} GiB" if h['commit_limit'] else 'Unavailable'),('NVIDIA GPU',', '.join(f"{g['name']} ({g['available']/hp.GIB:.1f}/{g['total']/hp.GIB:.1f} GiB free/total)" for g in h['gpus']) or 'Not detected by nvidia-smi'),('Output free space',f"{h['disk_free']/hp.GIB:.1f} GiB" if h['disk_free'] is not None else 'Unavailable')]:f.addRow(k,QLabel(str(v)))
        self.auto=QCheckBox('Automatically recommend defaults');self.auto.setChecked(self.s.value('automatic_cpu',True,type=bool));f.addRow(self.auto);self.profile=QComboBox();self.profile.addItems(hp.PROFILES);self.profile.setCurrentText(self.s.value('profile','Balanced'));f.addRow('Performance profile',self.profile)
        r=defaults();self.threads=QSpinBox();self.threads.setRange(1,r['thread_max']);self.threads.setValue(r['threads']);f.addRow(tr('CPU threads'),self.threads);self.batch=QSpinBox();self.batch.setRange(1,r['batch_max']);self.batch.setValue(r['batch']);f.addRow(tr('Patch batch'),self.batch)
        import dl_jobs
        dev_python,dev_default=dl_jobs.development_python('');self.py=QLineEdit(dev_python);b=QPushButton(tr('Browse…'));b.clicked.connect(self.browse);row=QHBoxLayout();row.addWidget(self.py);row.addWidget(b);f.addRow('Benchmark Python',row)
        self.dev=QComboBox();self.dev.addItems(['cpu','auto','cuda']);self.dev.setCurrentText(dev_default);f.addRow('Benchmark device',self.dev);self.model=QLineEdit();self.folder=QLineEdit();
        for label,w in [('Optional BG-03 model',self.model),('Optional approved image folder',self.folder)]:
            row=QHBoxLayout();row.addWidget(w);button=QPushButton(tr('Browse…'));button.clicked.connect(lambda _,w=w:self.browse_dir(w));row.addWidget(button);f.addRow(label,row)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);l.addWidget(self.log,1)
        self.run=QPushButton(tr('Run Hardware Benchmark'));self.run.clicked.connect(self.benchmark);l.addWidget(self.run);self.cancel=QPushButton('Cancel benchmark');self.cancel.setEnabled(False);self.cancel.clicked.connect(self.stop.set);l.addWidget(self.cancel);self.status=QLabel(tr('Ready'));l.addWidget(self.status);self.use=QPushButton('Use measured best as manual profile');self.use.setEnabled(False);self.use.clicked.connect(self.use_best);l.addWidget(self.use);save=QPushButton('Save for this PC');save.clicked.connect(self.save);l.addWidget(save);self.profile.currentTextChanged.connect(self.refresh);self.auto.toggled.connect(self.refresh);self.dev.currentTextChanged.connect(self.load_device_profile);self.load_device_profile();self.timer=QTimer(self);self.timer.timeout.connect(self.poll);self.log.setPlainText('Defaults are heuristic, not guaranteed optimal. Leave both optional folders empty for synthetic CNN timing; select both for BG-03 end-to-end image timing. Existing model/recipe stays unchanged. CUDA requires a compatible external Python. Auto falls back to CPU only before work starts.')
    def browse(self):
        p,_=QFileDialog.getOpenFileName(self,'Select approved Python executable',self.py.text())
        if p:self.py.setText(p)
    def browse_dir(self,w):
        p=QFileDialog.getExistingDirectory(self,'Select approved local folder',w.text())
        if p:w.setText(p)
    def load_device_profile(self,*args):
        r=defaults(self.dev.currentText());self.threads.setRange(1,r['thread_max']);self.batch.setRange(1,r['batch_max']);self.auto.blockSignals(True);self.auto.setChecked(self.s.value('automatic_'+r['kind'],True,type=bool) or self.s.value('fingerprint_'+r['kind'],'')!=r['fingerprint']);self.auto.blockSignals(False);self.threads.setValue(r['threads']);self.batch.setValue(r['batch']);self.best=None;self.use.setEnabled(False);self.refresh()
    def refresh(self,*args):
        self.threads.setEnabled(not self.auto.isChecked());self.batch.setEnabled(not self.auto.isChecked())
        if self.auto.isChecked():
            device=self.dev.currentText();r=hp.recommend(hp.detect(gpu=device!='cpu'),self.profile.currentText(),device);self.threads.setValue(r['threads']);self.batch.setValue(r['batch'])
    def save(self):
        if self.busy:return
        r=defaults(self.dev.currentText());kind=r['kind'];self.s.setValue('fingerprint_'+kind,r['fingerprint']);self.s.setValue('automatic_'+kind,self.auto.isChecked());self.s.setValue('profile',self.profile.currentText());self.s.setValue('threads_'+kind,self.threads.value());self.s.setValue('batch_'+kind,self.batch.value());self.s.sync();self.accept()
    def benchmark(self):
        if self.busy:return
        import dl_jobs
        py=self.py.text();device=self.dev.currentText();model=self.model.text().strip();folder=self.folder.text().strip();
        if bool(model)!=bool(folder):QMessageBox.warning(self,'Benchmark','Choose both model and image folder or leave both empty.');return
        if folder and QMessageBox.question(self,'Approved images','Use approved local non-Test images only. No model or recipe changes.')!=QMessageBox.StandardButton.Yes:return
        r=hp.recommend(hp.detect(gpu=device!='cpu'),self.profile.currentText(),device);self.busy=True;self.stop.clear();self.stage='Starting';self.run.setEnabled(False);self.cancel.setEnabled(True);self.use.setEnabled(False);self.dev.setEnabled(False);self.py.setEnabled(False);self.log.setPlainText('Running isolated hardware benchmark…')
        def work():
            try:result=dl_jobs.run(py,dict(action='hardware_benchmark',opt=dict(threads=r['threads'],batch=r['batch'],device=device),model=model,folder=folder),lambda s:setattr(self,'stage',s),self.stop.is_set)
            except Exception as ex:result={'status':'failed','error':str(ex)}
            self.q.put(result)
        threading.Thread(target=work,daemon=True).start();self.timer.start(300)
    def poll(self):
        self.status.setText(self.stage)
        try:r=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.busy=False;self.run.setEnabled(True);self.cancel.setEnabled(False);self.dev.setEnabled(True);self.py.setEnabled(True);self.status.setText(r['status']);self.log.setPlainText(json.dumps(r,indent=2));self.best=r.get('best') if r.get('device')==defaults(self.dev.currentText())['kind'] and r.get('status')=='complete' else None;self.use.setEnabled(bool(self.best))
    def use_best(self):
        if self.best:self.auto.setChecked(False);self.threads.setValue(self.best['threads']);self.batch.setValue(self.best['batch'])
    def reject(self):
        if not self.busy:super().reject()
    def closeEvent(self,e):
        if self.busy:e.ignore()
        else:super().closeEvent(e)
