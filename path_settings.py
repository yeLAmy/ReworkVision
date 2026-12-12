"""Per-workstation paths; never part of the model recipe."""
from language_ui import tr
from pathlib import Path
from datetime import datetime
import os, re

FIELDS = {'images':'Inspection images','recipe':'Recipes','training_ok':'Training OK','training_ng':'Training NG','validation_ok':'Validation OK','validation_ng':'Validation NG','reports':'Validation reports','testing_ok':'Testing OK','testing_ng':'Testing NG','calibration_ok':'Calibration OK','calibration_ng':'Calibration NG','results':'Inspection results','exports':'Image / CSV exports','recovery':'Validation recovery checkpoints','labels':'Label CSV files'}

def defaults():
    root=Path('D:/ReworkVision') if os.name=='nt' and Path('D:/ReworkVision').is_dir() else Path.home()/'ReworkVision'
    d={k:str(root/v) for k,v in {'images':'Images','recipe':'Recipe','reports':'Validate_result','results':'Results','exports':'Exports','labels':'Labels'}.items()}
    for stage,num in [('training','01'),('validation','02'),('testing','03'),('calibration','04')]:
        for label in ('ok','ng'):
            folder, prefix = ('03_Test', 'TEST') if stage == 'testing' else (num+'_'+stage.title(), stage.upper())
            d[stage+'_'+label]=str(root/'DataSet'/folder/(prefix+'_'+label.upper()))
    d['recovery']=str(Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision'/'validation_recovery')
    return d

def nearest(path):
    p=Path(path).expanduser()
    for candidate in (p,*p.parents):
        if candidate.is_dir():return str(candidate)
    return str(Path.home())

def report_folder(root, model, stamp=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    name='Validation_'+(stamp or datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))+'_'+re.sub(r'[^A-Za-z0-9_-]','_',str(model).upper())
    for i in range(1,100000):
        p=root/(name if i==1 else f'{name}_{i:03d}')
        try:p.mkdir();return p
        except FileExistsError:continue
    raise OSError('Too many report folder collisions')

class Paths:
    def __init__(self):
        from PySide6.QtCore import QSettings
        self.store=QSettings('ReworkVision','DefaultPaths')
    def get(self,key):
        from workspace_qt364 import path_default,store_for
        v=path_default(key)
        return str(v) if v is not None else str(self.store.value(key,defaults()[key]))
    def set(self,key,value):
        from workspace_qt364 import path_default,store_for
        store=store_for(key) if path_default(key) is not None else self.store
        store.setValue(key,str(value));store.sync()
    def start(self,key):return nearest(self.get(key))
    def save_start(self,key,name):return str(Path(self.start(key))/name)
    def browse(self,parent,key,title,current=None):
        from PySide6.QtWidgets import QFileDialog,QMessageBox
        p=QFileDialog.getExistingDirectory(parent,title,nearest(current or self.get(key)))
        if p:self.offer(parent,key,p)
        return p
    def offer(self,parent,key,p):
        from PySide6.QtWidgets import QMessageBox
        if Path(p)!=Path(self.get(key)) and QMessageBox.question(parent,'Default path','Use this folder as the default for '+FIELDS[key]+'?',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes:self.set(key,p)
    def dialog(self,parent):
        from PySide6.QtWidgets import QDialog,QVBoxLayout,QFormLayout,QScrollArea,QWidget,QHBoxLayout,QLineEdit,QPushButton,QLabel,QDialogButtonBox,QFileDialog,QMessageBox
        d=QDialog(parent);d.setWindowTitle('Default Paths');d.resize(800,650);v=QVBoxLayout(d);v.addWidget(QLabel('Workstation defaults only. Missing folders are not created automatically.'))
        scroll=QScrollArea();scroll.setWidgetResizable(True);body=QWidget();form=QFormLayout(body);scroll.setWidget(body);v.addWidget(scroll);edits={}
        for k,label in FIELDS.items():
            row=QHBoxLayout();e=QLineEdit(self.get(k));edits[k]=e;row.addWidget(e,1);b=QPushButton(tr('Browse…'));row.addWidget(b);status=QLabel();row.addWidget(status)
            def check(_,e=e,s=status):s.setText('Exists' if e.text().strip() and Path(e.text()).is_dir() else 'Missing')
            e.textChanged.connect(check);check('')
            def browse(_,e=e):
                p=QFileDialog.getExistingDirectory(d,'Choose folder',nearest(e.text() or str(Path.home())))
                if p:e.setText(p)
            b.clicked.connect(browse);form.addRow(label,row)
        reset=QPushButton('Restore Defaults');reset.clicked.connect(lambda:[e.setText(defaults()[k]) for k,e in edits.items()]);v.addWidget(reset)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Save|QDialogButtonBox.StandardButton.Cancel);v.addWidget(buttons);buttons.rejected.connect(d.reject)
        def save():
            if any(not e.text().strip() or not Path(e.text().strip()).is_absolute() for e in edits.values()):QMessageBox.warning(d,'Paths','All paths must be absolute and nonempty.');return
            for k,e in edits.items():self.set(k,e.text().strip())
            d.accept()
        buttons.accepted.connect(save);d.exec()
