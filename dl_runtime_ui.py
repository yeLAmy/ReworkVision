"""Optional backend diagnostics, executed outside the ML application."""
from language_ui import tr
import json,queue,threading
from pathlib import Path
from PySide6.QtCore import QTimer,QSettings
from PySide6.QtWidgets import QDialog,QVBoxLayout,QFormLayout,QHBoxLayout,QLineEdit,QPushButton,QFileDialog,QComboBox,QPlainTextEdit,QLabel
import dl_runtime
from dl_jobs import default_python, default_weights
class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle('Deep Learning Runtime · Experimental');self.resize(720,480)
        self.settings=QSettings('ReworkVision','DLRuntime');self.stop=threading.Event();self.q=queue.Queue();self.thread=None
        l=QVBoxLayout(self);l.addWidget(QLabel('Optional external Python environment. No changes to XGBoost or recipes.\nSynthetic feature probe only; no training or production decisions.'))
        form=QFormLayout();l.addLayout(form);self.py=QLineEdit(default_python(self.settings.value('python','')));self.weights=QLineEdit(default_weights(self.settings.value('weights',''),self.py.text()));self.dev=QComboBox();self.dev.addItems(['auto','cpu','cuda']);self.inputs=[self.py,self.weights,self.dev]
        for label,e in [('Python executable',self.py),('Local ResNet18 weights (optional)',self.weights)]:
            row=QHBoxLayout();row.addWidget(e);b=QPushButton(tr('Browse…'));b.clicked.connect(lambda _,e=e:self.browse(e));row.addWidget(b);self.inputs.append(b);form.addRow(label,row)
        form.addRow('Device',self.dev);hint=QLabel('Runtime detected: '+('Python executable found (run probe to verify)' if Path(self.py.text()).is_file() else 'Not installed — use approved Offline / Portable DL package'));hint.setWordWrap(True);l.addWidget(hint);self.output=QPlainTextEdit();self.output.setReadOnly(True);l.addWidget(self.output);self.run=QPushButton('Check Runtime & Features');self.run.clicked.connect(self.begin);l.addWidget(self.run);self.cancel=QPushButton(tr('Cancel'));self.cancel.clicked.connect(self.stop.set);self.cancel.setEnabled(False);l.addWidget(self.cancel);self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
    def browse(self,e):
        p,_=QFileDialog.getOpenFileName(self,'Select file',e.text())
        if p:e.setText(p)
    def begin(self):
        if self.thread and self.thread.is_alive():return
        py=self.py.text().strip();w=self.weights.text().strip();d=self.dev.currentText();self.settings.setValue('python',py);self.settings.setValue('weights',w);self.stop.clear();self.run.setEnabled(False);self.cancel.setEnabled(True)
        for x in self.inputs:x.setEnabled(False)
        self.output.setPlainText('Starting isolated runtime…')
        def work():
            try:r=dl_runtime.run_probe(py,d,w or None,self.stop.is_set)
            except Exception as e:r={'status':'failed','error':str(e)}
            self.q.put(r)
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();self.timer.start(250)
    def poll(self):
        try:r=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.output.setPlainText(json.dumps(r,indent=2));self.run.setEnabled(True);self.cancel.setEnabled(False)
        for x in self.inputs:x.setEnabled(True)
    def reject(self):
        if self.thread and self.thread.is_alive():self.stop.set();return
        super().reject()
