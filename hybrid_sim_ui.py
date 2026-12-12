from language_ui import tr
from pathlib import Path
from datetime import datetime
import json
from PySide6.QtWidgets import QDialog,QVBoxLayout,QFormLayout,QLineEdit,QPushButton,QHBoxLayout,QFileDialog,QLabel,QPlainTextEdit,QMessageBox
from PySide6.QtCore import QSettings
import dl_jobs,hybrid_sim
class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle('Hybrid Validation Simulation — historical scores');self.resize(820,600);l=QVBoxLayout(self);note=QLabel('Validation only. Exact identity required. No inference or production release. Use the XGBoost Advanced Only validation.csv and 2.14.4 Spatial benchmark folder.');note.setWordWrap(True);l.addWidget(note);f=QFormLayout();l.addLayout(f);self.ed={};settings=QSettings('ReworkVision','DLRuntime')
        for k,label,default,isfile in [('manifest','Audited manifest',dl_jobs.default_manifest(settings,parent.paths.get('exports')),False),('ml','XGBoost validation.csv','',True),('dl','Spatial benchmark folder','',False),('output','Output parent',parent.paths.get('exports'),False)]:
            w=QLineEdit(str(default or ''));b=QPushButton(tr('Browse…'));r=QHBoxLayout();r.addWidget(w);r.addWidget(b);f.addRow(label,r);self.ed[k]=w
            def choose(_,w=w,isfile=isfile):
                p=QFileDialog.getOpenFileName(self,'Choose CSV',w.text())[0] if isfile else QFileDialog.getExistingDirectory(self,'Choose folder',w.text())
                if p:w.setText(p)
            b.clicked.connect(choose)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);l.addWidget(self.log,1);b=QPushButton('Compare Six Modes');l.addWidget(b);b.clicked.connect(self.run)
    def run(self):
        p={k:w.text().strip() for k,w in self.ed.items()}
        try:
            if not all(p.values()):raise ValueError('Choose all four paths')
            if QMessageBox.question(self,'Validation provenance','Confirm the ML CSV is from the protected XGBoost validation run, not Test.')!=QMessageBox.StandardButton.Yes:return
            out=Path(p['output'])/('HybridSimulation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));r=hybrid_sim.run(p['manifest'],p['ml'],p['dl'],out);self.log.setPlainText(str(out)+'\n'+json.dumps(r,indent=2))
        except Exception as exc:QMessageBox.warning(self,'Simulation',str(exc))
