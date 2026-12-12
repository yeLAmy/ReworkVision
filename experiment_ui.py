import workspace364 as ws
"""One build, one queue; full training and validation run locally only."""
from language_ui import tr
import json,threading,queue
from pathlib import Path
from datetime import datetime
from PySide6.QtCore import QSettings,QTimer,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QFormLayout,QHBoxLayout,QLabel,QLineEdit,QPushButton,QFileDialog,QSpinBox,QComboBox,QCheckBox,QPlainTextEdit,QMessageBox)
import dl_jobs
from hardware_ui import defaults
from experiment_guide import tooltip
import knowledge_ui
class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle('Automated Feature / Bank Experiment Queue');self.resize(900,690);self.q=queue.Queue();self.stop=threading.Event();self.thread=None;self.stage='Ready';self.ed={};self.controls=[];self.out=None
        settings=QSettings('ReworkVision','DLRuntime');l=QVBoxLayout(self);note=QLabel('Experimental: Training OK + Validation only. No Test scoring. Candidate cache reused across bank sizes. Completed feature stages can be resumed. Full queue may be computationally expensive.');note.setWordWrap(True);l.addWidget(note);guide=QPushButton(tr("Experiment Settings Guide / 설정 설명"));guide.clicked.connect(lambda:knowledge_ui.Dialog(self,"Experiment Settings Guide").exec());l.addWidget(guide);self.form=QFormLayout();l.addLayout(self.form)
        dev_python,dev_default=dl_jobs.development_python(settings.value('python',''));self.path('python',tr('Python executable'),dev_python,True);self.path('manifest','Audited manifest',dl_jobs.default_manifest(settings,parent.paths.get('exports')),False);self.path('weights',tr('ResNet18 weights'),dl_jobs.default_weights(settings.value('weights',''),self.ed['python'].text()),True);self.path('output',tr('Output parent'),ws.output('04_Experiments',parent.paths.get('exports')),False);self.path('resume','Resume existing queue (optional)','',False)
        self.presets={};self.banks={}
        for k,t in [('MS-00','256 / L2+L3 control'),('MS-01','256 / L1'),('MS-02','256 / L1+L2'),('MS-03','128 / L2+L3'),('MS-04','128 / L1+L2')]:self.check(self.presets,k,t,k=='MS-01')
        for k,t in [('MB-00','2048 candidates / 10% / cap 512'),('MB-01','2048 / 25% / cap 512'),('MB-02','4096 / 12.5% / cap 512'),('MB-03','4096 / 25% / cap 1024')]:self.check(self.banks,k,t,k in ('MB-00','MB-01'))
        r=defaults(dev_default);self.threads=self.spin('CPU threads',r['threads'],r['thread_max']);self.batch=self.spin('Patch batch',r['batch'],r['batch_max']);self.device=QComboBox();self.device.addItems(['cpu','auto','cuda']);self.device.setCurrentText(dev_default);self.form.addRow(tr('Compute device'),self.device);self.controls.append(self.device);self.device.currentTextChanged.connect(self.apply_device_defaults);self.status=QLabel(tr('Ready'));l.addWidget(self.status);self.log=QPlainTextEdit();self.log.setReadOnly(True);l.addWidget(self.log,1);r=QHBoxLayout();l.addLayout(r);self.start=QPushButton(tr('Run Selected Queue'));self.cancel=QPushButton(tr('Cancel'));self.open=QPushButton('Open Results');self.cancel.setEnabled(False);self.open.setEnabled(False)
        for b in (self.start,self.cancel,self.open):r.addWidget(b)
        self.start.clicked.connect(self.begin);self.cancel.clicked.connect(self.stop.set);self.open.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out))));self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
    def apply_device_defaults(self,device):
        r=defaults(device);self.threads.setRange(1,r['thread_max']);self.batch.setRange(1,r['batch_max']);self.threads.setValue(r['threads']);self.batch.setValue(r['batch'])
    def path(self,k,label,value,file):
        w=QLineEdit(str(value or ''));b=QPushButton(tr('Browse…'));r=QHBoxLayout();r.addWidget(w);r.addWidget(b);self.form.addRow(label,r);self.ed[k]=w;self.controls.extend((w,b))
        def choose():
            v=QFileDialog.getOpenFileName(self,label,w.text())[0] if file else QFileDialog.getExistingDirectory(self,label,w.text())
            if v:w.setText(v)
        b.clicked.connect(choose)
    def check(self,d,k,t,default):
        w=QCheckBox(k+' — '+t);w.setChecked(default);w.setToolTip(tooltip(k));d[k]=w;self.form.addRow(w);self.controls.append(w)
    def spin(self,label,v,maxv):
        w=QSpinBox();w.setRange(1,maxv);w.setValue(v);self.form.addRow(label,w);self.controls.append(w);return w
    def begin(self):
        p={k:w.text().strip() for k,w in self.ed.items()};presets=[k for k,w in self.presets.items() if w.isChecked()];banks=[k for k,w in self.banks.items() if w.isChecked()]
        try:
            if not Path(p['python']).is_file() or not Path(p['weights']).is_file() or not dl_jobs.complete_manifest(p['manifest']) or not p['output'] or not presets or not banks:raise ValueError('Select valid runtime, weights, manifest, output and experiments')
            self.out=Path(p['resume']) if p['resume'] else Path(p['output'])/('ExperimentQueue_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            if p['resume'] and not (self.out/'queue_config.json').is_file():raise ValueError('Choose an existing queue folder')
            job=dict(action='experiment_queue',manifest=p['manifest'],weights=p['weights'],output=str(self.out),opt=dict(threads=self.threads.value(),batch=self.batch.value(),device=self.device.currentText()),presets=presets,bank_variants=banks)
            if QMessageBox.question(self,'Run experiments',f'{len(presets)} feature configurations × {len(banks)} bank variants. Existing models unchanged. Confirm approved local data.')!=QMessageBox.StandardButton.Yes:return
        except Exception as exc:QMessageBox.warning(self,'Settings',str(exc));return
        self.stop.clear();self.stage='Starting';self.log.clear();self.start.setEnabled(False);self.cancel.setEnabled(True);self.open.setEnabled(False)
        for w in self.controls:w.setEnabled(False)
        def work():
            try:r=dl_jobs.run(p['python'],job,lambda s:setattr(self,'stage',s),self.stop.is_set)
            except Exception as exc:r={'status':'failed','error':str(exc)}
            self.q.put(r)
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();self.timer.start(250)
    def poll(self):
        self.status.setText(self.stage)
        try:r=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.status.setText(r['status'].upper());self.log.setPlainText(json.dumps(r,indent=2));self.start.setEnabled(True);self.cancel.setEnabled(False);self.open.setEnabled(self.out.is_dir())
        if r['status']=='complete':
            try:ws.record_output('queue',self.out,self.ed['manifest'].text())
            except Exception as e:self.log.appendPlainText('Workspace: '+str(e))
        for w in self.controls:w.setEnabled(True)
    def reject(self):
        if self.thread and self.thread.is_alive():self.stop.set();return
        super().reject()
    def closeEvent(self,event):
        if self.thread and self.thread.is_alive():self.stop.set();event.ignore();return
        super().closeEvent(event)
