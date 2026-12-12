"""Model library and per-run review history; all candidates are shadow-only."""
import json,threading,queue,csv
from pathlib import Path
from PySide6.QtCore import Qt,QTimer,QSettings,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QLineEdit,QComboBox,QPushButton,QTableWidget,QTableWidgetItem,QFileDialog,QMessageBox,QInputDialog,QAbstractItemView,QPlainTextEdit)
from language_ui import tr
from model_registry36 import Registry,verify,export_model
from inspection_store36 import Store
from comparison_checkpoint import digest,lock
import dl_jobs

class Manager(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle(tr('Unified DL Model Manager'));self.resize(1100,620);self.reg=Registry();self.root=parent.paths.get('exports');self.ids=[];self.q=queue.Queue();self.worker=None
        l=QVBoxLayout(self);label=QLabel(tr('Experimental candidates only. Registration verifies artifact hashes, not production fitness. Select TOP and BOTTOM independently.'));label.setWordWrap(True);l.addWidget(label)
        self.table=QTableWidget(0,6);self.table.setHorizontalHeaderLabels([tr(x) for x in ('Model','Type','TOP threshold','BOTTOM threshold','Model ID','Folder')]);self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);l.addWidget(self.table)
        r=QHBoxLayout();l.addLayout(r);self.buttons=[]
        for title,fn in [('Import Model…',self.add),('Scan Export Folder',self.scan),('Verify Integrity',self.verify_selected),('Open Model Folder',self.open_folder),('Export model ZIP…',self.export_model)]:
            b=QPushButton(tr(title));b.clicked.connect(fn);r.addWidget(b);self.buttons.append(b)
        f=QFormLayout();l.addLayout(f);self.top=QComboBox();self.bottom=QComboBox();f.addRow('TOP',self.top);f.addRow('BOTTOM',self.bottom);self.save=QPushButton(tr('Save shadow selection'));self.save.clicked.connect(self.select);f.addRow(self.save);self.buttons.append(self.save);self.status=QLabel();self.status.setWordWrap(True);l.addWidget(self.status);self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumHeight(100);l.addWidget(self.log);self.timer=QTimer(self);self.timer.timeout.connect(self.poll);self.refresh();self.table.itemSelectionChanged.connect(self.details)
    def weights(self):return dl_jobs.default_weights(QSettings('ReworkVision','DLRuntime').value('weights',''))
    def refresh(self):
        d=self.reg.load();self.ids=list(d['models']);self.table.setRowCount(len(self.ids));self.top.clear();self.bottom.clear();self.top.addItem(tr('Not selected'),'');self.bottom.addItem(tr('Not selected'),'')
        for i,k in enumerate(self.ids):
            m=d['models'][k];label=m['name']+' · '+m['kind']+' · '+k[:8];self.top.addItem(label,k);self.bottom.addItem(label,k)
            for j,v in enumerate([m['name'],m['kind'],str(m['orientation']['TOP']['threshold']),str(m['orientation']['BOTTOM']['threshold']),k[:16],m['folder']]):self.table.setItem(i,j,QTableWidgetItem(v))
        for o,w in [('TOP',self.top),('BOTTOM',self.bottom)]:w.setCurrentIndex(max(0,w.findData(d['selection'].get(o,''))))
        self.table.resizeColumnsToContents();self.table.horizontalHeader().setStretchLastSection(True)
    def work(self,fn):
        if self.worker and self.worker.is_alive():return
        for b in self.buttons:b.setEnabled(False)
        self.status.setText(tr('Working…'))
        def run():
            try:self.q.put((True,fn()))
            except Exception as e:self.q.put((False,str(e)))
        self.worker=threading.Thread(target=run,daemon=True);self.worker.start();self.timer.start(150)
    def poll(self):
        try:ok,msg=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.refresh();self.log.setPlainText(str(msg));self.status.setText(tr('Complete') if ok else tr('Failed'))
        for b in self.buttons:b.setEnabled(True)
    def add(self):
        kind,ok=QInputDialog.getItem(self,tr('Import Model…'),tr('DL model type'),['bg03','orientation','efficientad'],0,False)
        if not ok:return
        p=QFileDialog.getExistingDirectory(self,tr('Open Model Folder'),str(self.root or ''))
        if not p:return
        w=self.weights()
        if kind=='orientation' and not w and not Path(p,'weights','resnet18-f37072fd.pth').is_file():w=QFileDialog.getOpenFileName(self,tr('ResNet18 weights'),'', 'Weights (*.pth)')[0]
        if kind=='orientation' and not w and not Path(p,'weights','resnet18-f37072fd.pth').is_file():return
        self.work(lambda:self.reg.register(p,kind,w)['name'])
    def scan(self):
        p=QFileDialog.getExistingDirectory(self,tr('Scan Export Folder'),str(self.root or ''))
        if not p:return
        w=self.weights()
        def work():
            found,errors=self.reg.scan(p,w);return f'{len(found)} registered\n'+'\n'.join(errors)
        self.work(work)
    def current(self):
        i=self.table.currentRow();return self.reg.load()['models'][self.ids[i]] if 0<=i<len(self.ids) else None
    def details(self):
        if self.worker and self.worker.is_alive():return
        m=self.current()
        if m:self.log.setPlainText(json.dumps({'model':m['name'],'kind':m['kind'],'orientation':m['orientation'],'id':m['id'],'production_ready':False},indent=2))
    def export_model(self):
        m=self.current()
        if not m:return
        p=QFileDialog.getSaveFileName(self,tr('Export model ZIP…'),m['name']+'.zip','ZIP (*.zip)')[0]
        if p:self.work(lambda:export_model(m,p))
    def verify_selected(self):
        m=self.current()
        if m:self.work(lambda:verify(m)['id'])
    def open_folder(self):
        m=self.current()
        if m:QDesktopServices.openUrl(QUrl.fromLocalFile(m['folder']))
    def select(self):
        a,b=self.top.currentData(),self.bottom.currentData()
        if not a or not b:QMessageBox.warning(self,tr('Settings'),tr('Select both views'));return
        self.work(lambda:(self.reg.select(a,b),tr('Shadow selection saved'))[1])
    def reject(self):
        if self.worker and self.worker.is_alive():return
        super().reject()
    def closeEvent(self,event):
        if self.worker and self.worker.is_alive():event.ignore();return
        super().closeEvent(event)

class History(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle(tr('Inspection History & Manual Review'));self.resize(1100,650);self.root=parent.paths.get('exports');self.folder=None;self.rows=[];l=QVBoxLayout(self);r=QHBoxLayout();l.addLayout(r);self.runs=QComboBox();r.addWidget(self.runs,1);b=QPushButton(tr('Browse…'));b.clicked.connect(self.browse);r.addWidget(b);b=QPushButton(tr('Reload'));b.clicked.connect(self.refresh);r.addWidget(b);self.runs.currentIndexChanged.connect(self.choose);self.search=QLineEdit();self.search.setPlaceholderText(tr('Search Cell ID'));self.search.textChanged.connect(self.display);l.addWidget(self.search);self.table=QTableWidget(0,7);self.table.setHorizontalHeaderLabels([tr(x) for x in ('Cell ID','Orientation','Filename','Operational ML','DL Score','Manual label','SHA256')]);self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);l.addWidget(self.table);self.status=QLabel();l.addWidget(self.status);r=QHBoxLayout();l.addLayout(r)
        for name,fn in [('Open original',self.open_original),('Mark OK',lambda:self.label('OK')),('Mark NG',lambda:self.label('NG')),('Clear Label',lambda:self.label('CLEAR')),('Export manual review…',self.export)]:
            b=QPushButton(tr(name));b.clicked.connect(fn);r.addWidget(b)
        self.refresh()
    def refresh(self):
        previous=self.runs.currentData();self.runs.blockSignals(True);self.runs.clear();self.runs.addItem(tr('Not selected'),'')
        if self.root and Path(self.root).is_dir():
            for p in sorted(Path(self.root).glob('HybridShadow_*'),reverse=True):
                if (p/'inspection.sqlite3').is_file():self.runs.addItem(p.name,str(p))
        if previous and self.runs.findData(previous)<0 and Path(previous,'inspection.sqlite3').is_file():self.runs.addItem(Path(previous).name,previous)
        self.runs.setCurrentIndex(max(0,self.runs.findData(previous)));self.runs.blockSignals(False);self.choose()
    def browse(self):
        p=QFileDialog.getExistingDirectory(self,tr('Browse…'),str(self.root or ''))
        if p and Path(p,'inspection.sqlite3').is_file():
            if self.runs.findData(p)<0:self.runs.addItem(Path(p).name,p)
            self.runs.setCurrentIndex(self.runs.findData(p))
    def choose(self,*args):
        self.folder=self.runs.currentData();self.rows=[];self.latest={}
        if self.folder:
            try:
                with Store(self.folder) as db:self.rows=db.all();self.latest={r['idx']:r['label'] for r in db.labels()};status=db.get('status','unknown')
                self.status.setText(f'{status} · {len(self.rows)} files')
            except Exception as e:self.status.setText(str(e))
        self.display()
    def display(self,*args):
        q=self.search.text().casefold();self.visible=[r for r in self.rows if r['ml'] and r['alias_of'] is None and (q in r['cell'].casefold() or q in Path(r['path']).name.casefold())];self.table.setRowCount(len(self.visible))
        for i,r in enumerate(self.visible):
            ml=json.loads(r['ml']);dl=json.loads(r['dl']) if r['dl'] else {};values=[r['cell'],r['orientation'],Path(r['path']).name,ml['ml_category'],str(dl.get('score','')),self.latest.get(r['idx'],''),r['sha'][:16]]
            for j,v in enumerate(values):self.table.setItem(i,j,QTableWidgetItem(v))
    def current(self):
        i=self.table.currentRow();return self.visible[i] if 0<=i<len(self.visible) else None
    def open_original(self):
        r=self.current()
        if r:
            try:
                if digest(r['path'])!=r['sha']:raise ValueError('Original changed')
                QDesktopServices.openUrl(QUrl.fromLocalFile(r['path']))
            except Exception as e:QMessageBox.warning(self,'Source',str(e))
    def label(self,label):
        r=self.current()
        if not r:return
        reviewer,ok=QInputDialog.getText(self,tr('Manual label'),tr('Reviewer')); 
        if not ok or not reviewer.strip():return
        notes,ok=QInputDialog.getText(self,tr('Manual label'),tr('Notes (optional)'))
        if not ok:return
        try:
            with lock(Path(self.folder)/'run.lock'),Store(self.folder) as db:
                if digest(r['path'])!=r['sha']:raise ValueError('Original changed; label rejected')
                db.label(r['idx'],label,reviewer,notes)
            self.choose()
        except Exception as e:QMessageBox.warning(self,'Review',str(e))
    def export(self):
        if not self.folder:return
        p=QFileDialog.getSaveFileName(self,tr('Export manual review…'),str(Path(self.folder)/'manual_review.csv'),'CSV (*.csv)')[0]
        if not p:return
        try:
            with Store(self.folder) as db:rows=db.labels()
            with open(p,'w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['id','idx','label','reviewer','notes','ts','path','sha','cell','orientation']);w.writeheader();w.writerows(rows)
        except Exception as e:QMessageBox.warning(self,'Export',str(e))
