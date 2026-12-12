"""Validation-only tools; run in background, never authorize production."""
from pathlib import Path
from datetime import datetime
import json,threading,queue,re
from PySide6.QtCore import QSettings,QTimer
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QFormLayout,QHBoxLayout,QLabel,QLineEdit,QPushButton,QFileDialog,QComboBox,QSpinBox,QPlainTextEdit,QMessageBox,QProgressBar)
import dl_jobs,safety363
import workspace364 as ws
from language_ui import tr
from model_registry36 import model_record
from hardware_ui import defaults
class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.parent_window=parent;self.setWindowTitle('PatchCore Reproducibility / Candidate Freeze');self.resize(760,580);self.settings=QSettings('ReworkVision','Safety363');self.q=queue.Queue();self.stop=threading.Event();self.thread=None;self.stage='Ready';self.fields={};self.controls=[]
        l=QVBoxLayout(self);note=QLabel('Validation only: local reference images, fixed MS-01/MB-01 TOP and MS-03/MB-01 BOTTOM. No training, no Test, no automatic release. / 기존 검증 데이터 전용.');note.setWordWrap(True);l.addWidget(note);self.form=QFormLayout();l.addLayout(self.form)
        dl=QSettings('ReworkVision','DLRuntime');cmp=QSettings('ReworkVision','Comparison34');exports=ws.output('05_Validation/Reproducibility',parent.paths.get('exports'));py=dl_jobs.default_python(dl.value('python',''))
        self.path('manifest','Original audited manifest',ws.portable('repro_manifest',ws.portable('manifest',self.settings.value('manifest',dl_jobs.default_manifest(dl,exports)))),False)
        self.path('queue','Completed MS / MB queue',ws.portable('queue',self.settings.value('queue',cmp.value('queue',dl.value('orientation_queue','')))),False)
        self.path('weights','ResNet18 weights',dl_jobs.default_weights(self.settings.value('weights',dl.value('weights','')),py),True)
        self.path('python','DL Python executable',py if ws.active() else self.settings.value('python',py),True)
        self.path('output','Output parent',exports if ws.active() else self.settings.value('output',exports),False)
        self.device=QComboBox();self.device.addItems(['cpu','cuda']);self.form.addRow('Compute device',self.device);self.controls.append(self.device)
        r=defaults('cpu');self.threads=QSpinBox();self.threads.setRange(1,r['thread_max']);self.threads.setValue(r['threads']);self.batch=QSpinBox();self.batch.setRange(1,r['batch_max']);self.batch.setValue(r['batch']);self.form.addRow('CPU threads',self.threads);self.form.addRow('Patch batch',self.batch);self.controls.extend([self.threads,self.batch]);self.device.currentTextChanged.connect(self.hardware)
        self.form.addRow('Frozen candidate safety margin',QLabel('0.00010 (Orientation PatchCore only)'));self.form.addRow('Candidate policy',QLabel('XGBoost .18 / .90; Hybrid Selective .05 / .90; preserve ML flags'))
        self.status=QLabel('Ready');self.status.setWordWrap(True);l.addWidget(self.status);self.bar=QProgressBar();self.bar.setRange(0,0);l.addWidget(self.bar);self.log=QPlainTextEdit();self.log.setReadOnly(True);l.addWidget(self.log,1)
        h=QHBoxLayout();l.addLayout(h);self.run=QPushButton('Run Reproducibility Test');self.freeze=QPushButton('Freeze Candidate Configuration');self.cancel=QPushButton('Cancel Test');self.cancel.setEnabled(False)
        for w in (self.run,self.freeze,self.cancel):h.addWidget(w)
        self.run.clicked.connect(lambda:self.begin(False));self.freeze.clicked.connect(lambda:self.begin(True));self.cancel.clicked.connect(self.stop.set);self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
    def hardware(self,device):
        r=defaults(device);self.threads.setRange(1,r['thread_max']);self.threads.setValue(r['threads']);self.batch.setRange(1,r['batch_max']);self.batch.setValue(r['batch'])
    def path(self,key,label,value,file):
        w=QLineEdit(str(value or ''));b=QPushButton('Browse…');h=QHBoxLayout();h.addWidget(w);h.addWidget(b);self.form.addRow(label,h);self.fields[key]=w;self.controls.extend((w,b))
        def choose():
            s=QFileDialog.getOpenFileName(self,label,w.text())[0] if file else QFileDialog.getExistingDirectory(self,label,w.text())
            if s:w.setText(s)
        b.clicked.connect(choose)
    def begin(self,freeze):
        if self.thread and self.thread.is_alive():return
        p={k:w.text().strip() for k,w in self.fields.items()};device=self.device.currentText();threads=self.threads.value();batch=self.batch.value()
        if not p['output'] or not p['queue'] or not p['weights'] or (not freeze and (not p['manifest'] or not p['python'])):QMessageBox.warning(self,'Settings','Select required paths');return
        if QMessageBox.question(self,'Experimental only','Confirm approved local data; no production release or Test image access.')!=QMessageBox.StandardButton.Yes:return
        doc=self.parent_window.snapshot() if freeze else None;out=Path(p['output'])/(('Candidate363_' if freeze else 'Repro363_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        for k,v in p.items():self.settings.setValue(k,v)
        self.stop.clear();self.bar.setValue(0);self.stage='Verifying inputs…';self.log.clear();self.run.setEnabled(False);self.freeze.setEnabled(False);self.cancel.setEnabled(not freeze)
        for w in self.controls:w.setEnabled(False)
        def work():
            try:
                m=model_record(p['queue'],'orientation',p['weights'])
                if freeze:
                    if out.resolve().is_relative_to(Path(m['folder']).resolve()):raise ValueError('Output must be outside model directory')
                    result=safety363.freeze(doc,m,safety363.DEFAULT_MARGIN,out)
                else:result=safety363.run_repro(p['manifest'],m,p['python'],device,threads,batch,out,safety363.DEFAULT_MARGIN,lambda s:setattr(self,'stage',s),self.stop.is_set,ws.dataset_root() if ws.active() else None)
                self.q.put({'status':'complete','output':str(out),'result':result})
            except Exception as exc:self.q.put({'status':'failed','output':str(out),'error':str(exc)})
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();self.timer.start(250)
    def poll(self):
        self.status.setText(self.stage);m=re.search(r'DL secondary (\d+)/(\d+)',self.stage)
        if m:self.bar.setRange(0,int(m[2]));self.bar.setValue(int(m[1]))
        try:r=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.status.setText(r['status']);self.log.setPlainText(json.dumps(r,indent=2,ensure_ascii=False));self.run.setEnabled(True);self.freeze.setEnabled(True);self.cancel.setEnabled(False)
        for w in self.controls:w.setEnabled(True)
        if r['status']=='complete':self.bar.setValue(self.bar.maximum())
    def reject(self):
        if self.thread and self.thread.is_alive():self.stop.set();self.status.setText('Cancellation requested; wait for worker to stop.');return
        super().reject()
    def closeEvent(self,event):
        if self.thread and self.thread.is_alive():self.stop.set();event.ignore();return
        super().closeEvent(event)
