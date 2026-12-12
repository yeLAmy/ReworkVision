import workspace364 as ws
"""Modal dataset builder; worker never touches Qt objects."""
from language_ui import tr
import threading,queue,json
from pathlib import Path
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QPlainTextEdit, QDialogButtonBox, QComboBox, QCheckBox, QTableWidget, QTableWidgetItem, QTabWidget, QHeaderView, QAbstractItemView
from PySide6.QtCore import QTimer,Qt,QSettings
from PySide6.QtWidgets import QDialog,QVBoxLayout,QFormLayout,QLineEdit,QPushButton,QHBoxLayout,QFileDialog,QLabel,QMessageBox
import patch_dataset
import dl_jobs
from patch_settings import PatchSettings
from patch_settings_ui import SettingsDialog
import roi_config

class Dialog(QDialog):
    def __init__(self,parent,config):
        super().__init__(parent);self.setWindowTitle('Dataset & Patch Management');self.resize(780,420);self.config=config;self.cfg=PatchSettings(tuple(roi_config.groups(config)));self.stop=threading.Event();self.q=queue.Queue();self.thread=None;self.stage='';self.report_path=None;self.report_doc=None;self.manual_keep=[];layout=QVBoxLayout(self);layout.addWidget(QLabel('Folder labels are ground truth. No source images are moved or copied.\nScan scope: selected folders only (subfolders ignored).'));form=QFormLayout();layout.addLayout(form);self.ed={};self.inputs=[]
        for k in (*patch_dataset.KEYS,'output'):
            e=QLineEdit(ws.output('03_Datasets/Manifests',parent.paths.get('exports')) if k=='output' else parent.paths.get(k));b=QPushButton(tr('Browse…'));b.clicked.connect(lambda _,e=e:self.browse(e));r=QHBoxLayout();r.addWidget(e);r.addWidget(b);form.addRow(k.replace('_',' ').title(),r);self.ed[k]=e;self.inputs.extend([e,b])
        self.policy=QComboBox();self.policy.addItems(['all','earliest','latest','block','manual']);form.addRow('Repeated captures',self.policy);self.exclude=QCheckBox('Exclude Training overlap from Validation (manifest only)');form.addRow(self.exclude);self.inputs.extend([self.policy,self.exclude]);self.settings=QPushButton('Patch Settings…');self.settings.clicked.connect(self.configure);layout.addWidget(self.settings);self.inputs.append(self.settings);self.status=QLabel(tr('Ready'));self.status.setWordWrap(True);layout.addWidget(self.status);self.start=QPushButton('Audit & Generate Manifest');self.start.clicked.connect(lambda:self.begin());layout.addWidget(self.start);self.resume=QPushButton('Resume Manifest…');self.resume.clicked.connect(self.resume_job);layout.addWidget(self.resume);self.inputs.append(self.resume);self.cancel=QPushButton(tr('Cancel'));self.cancel.clicked.connect(self.stop.set);self.cancel.setEnabled(False);layout.addWidget(self.cancel);self.report_btn=QPushButton('View Audit Report');self.report_btn.clicked.connect(self.view_report);self.report_btn.setEnabled(False);self.folder_btn=QPushButton('Open Report Folder');self.folder_btn.clicked.connect(self.open_report);self.folder_btn.setEnabled(False);r=QHBoxLayout();r.addWidget(self.report_btn);r.addWidget(self.folder_btn);self.resolve_btn=QPushButton('Resolve Repeated Captures…');self.resolve_btn.clicked.connect(self.resolve_repeats);self.resolve_btn.setEnabled(False);r.addWidget(self.resolve_btn);layout.addLayout(r);self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
    def view_report(self):
        if self.report_doc is None:return
        d=QDialog(self);d.setWindowTitle('Dataset Audit Report');d.resize(1000,680);l=QVBoxLayout(d);doc=self.report_doc;counts=doc['counts'];l.addWidget(QLabel(f'{doc["status"].upper()} · {doc["sources"]} sources · {counts.get("included",0)} included · {counts.get("excluded",0)} excluded · {counts.get("duplicate_skipped",0)} duplicates'));tabs=QTabWidget();l.addWidget(tabs)
        table=QTableWidget(0,4);table.setHorizontalHeaderLabels(['Dataset','Found','Included','Excluded / duplicate']);table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for k in patch_dataset.KEYS:
            row=table.rowCount();table.insertRow(row);found=counts.get(k,0);included=counts.get('included_'+k,0)
            for j,v in enumerate([k,found,included,found-included]):table.setItem(row,j,QTableWidgetItem(str(v)))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);tabs.addTab(table,'Summary')
        detail=QTableWidget(0,4);detail.setHorizontalHeaderLabels(['Severity','Issue','Cell / group','Path / detail']);detail.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for level,items in [('BLOCK',doc['issues']),('WARNING',doc.get('warnings',[]))]:
            for item in items:
                for path in item.get('paths') or [item.get('path',json.dumps(item,ensure_ascii=False))]:
                    i=detail.rowCount();detail.insertRow(i)
                    for j,v in enumerate((level,item['type'],item.get('cell_id',item.get('key','')),path)):detail.setItem(i,j,QTableWidgetItem(str(v)))
        detail.horizontalHeader().setStretchLastSection(True);tabs.addTab(detail,'Issues / warnings');t=QPlainTextEdit();t.setReadOnly(True);t.setPlainText(json.dumps(doc,indent=2,ensure_ascii=False));tabs.addTab(t,'Raw JSON');b=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);b.rejected.connect(d.reject);l.addWidget(b);d.exec()
    def resolve_repeats(self):
        if not self.report_doc:return
        items=[i for i in self.report_doc['issues']+self.report_doc.get('warnings',[]) if i['type'] in ('multiple_distinct_views','manual_selection_required')]
        if not items:QMessageBox.information(self,'Repeated captures','No repeated capture groups reported.');return
        d=QDialog(self);d.setWindowTitle('Select repeated captures to keep');d.resize(1050,620);l=QVBoxLayout(d);l.addWidget(QLabel('Keep at least one image per group. No source files are modified. Double-click a path to open it with the local image viewer.'));t=QTableWidget(0,3);t.setHorizontalHeaderLabels(['Keep','Split / Cell / View','File']);t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);rows=[]
        for item in items:
            for path in item['paths']:
                row=t.rowCount();t.insertRow(row);c=QTableWidgetItem();c.setFlags(Qt.ItemFlag.ItemIsEnabled|Qt.ItemFlag.ItemIsUserCheckable);c.setCheckState(Qt.CheckState.Checked if not self.manual_keep or path in self.manual_keep else Qt.CheckState.Unchecked);t.setItem(row,0,c);t.setItem(row,1,QTableWidgetItem(' / '.join(item['key'])));t.setItem(row,2,QTableWidgetItem(path));rows.append((tuple(item['key']),path))
        t.horizontalHeader().setStretchLastSection(True);t.cellDoubleClicked.connect(lambda row,col:QDesktopServices.openUrl(QUrl.fromLocalFile(rows[row][1])) if col==2 else None);l.addWidget(t);b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);b.accepted.connect(d.accept);b.rejected.connect(d.reject);l.addWidget(b)
        if d.exec():
            kept=[(k,p) for i,(k,p) in enumerate(rows) if t.item(i,0).checkState()==Qt.CheckState.Checked]
            if {k for k,p in kept}!={k for k,p in rows}:QMessageBox.warning(self,'Repeated captures','Each group must retain at least one image.');return
            self.manual_keep=[p for k,p in kept];self.policy.setCurrentText('manual');self.status.setText(f'{len(self.manual_keep)} selected. Run Audit & Generate Manifest again.')
    def open_report(self):
        if self.report_path is not None:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.report_path)))
    def browse(self,e):
        p=QFileDialog.getExistingDirectory(self,'Choose folder',e.text())
        if p:e.setText(p)
    def configure(self):
        d=SettingsDialog(self,tuple(roi_config.groups(self.config)),self.cfg)
        if d.exec():self.cfg=d.result_settings
    def resume_job(self):
        p=QFileDialog.getExistingDirectory(self,'Choose interrupted manifest folder',self.ed['output'].text())
        if not p:return
        try:
            base=json.loads((Path(p)/'dataset_checkpoint.json').read_text(encoding='utf-8'))['base']
            if base['config']!=self.config:raise ValueError('Active ROI differs from checkpoint')
            for k,v in base['folders'].items():self.ed[k].setText(v)
            self.cfg=patch_dataset.settings_from(base['settings']);self.policy.setCurrentText(base['policy']);self.manual_keep=base.get('manual_keep',[]);self.exclude.setChecked(base['exclude_validation']);self.ed['output'].setText(str(Path(p).parent));self.begin(p)
        except Exception as e:QMessageBox.warning(self,'Resume',str(e))
    def begin(self,resume=None):
        if self.thread and self.thread.is_alive():return
        paths={k:e.text().strip() for k,e in self.ed.items()}
        if not all(paths.values()):QMessageBox.warning(self,'Dataset','Choose all folders.');return
        policy=self.policy.currentText();exclude=self.exclude.isChecked()
        if exclude and not resume and QMessageBox.question(self,'Confirm exclusion','Exclude all Validation images with Training Cell IDs from this manifest? Source files stay unchanged. Test overlaps always block.')!=QMessageBox.StandardButton.Yes:return
        self.stop.clear();self.report_btn.setEnabled(False);self.folder_btn.setEnabled(False);self.resolve_btn.setEnabled(False);self.start.setEnabled(False);self.cancel.setEnabled(True)
        for w in self.inputs:w.setEnabled(False)
        def work():
            try:self.q.put(('done',patch_dataset.run(paths,paths['output'],self.config,self.cfg,lambda s:setattr(self,'stage',s),self.stop.is_set,policy,exclude,resume,self.manual_keep)))
            except Exception as e:self.q.put(('error',str(e)))
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();self.timer.start(300)
    def poll(self):
        self.status.setText(self.stage)
        try:kind,result=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.start.setEnabled(True);self.cancel.setEnabled(False)
        for w in self.inputs:w.setEnabled(True)
        if kind=='error':self.status.setText(result);return
        p,doc=result;self.report_path=p;self.report_doc=doc;self.report_btn.setEnabled(True);self.folder_btn.setEnabled(True);self.resolve_btn.setEnabled(True);self.status.setText(f'{doc["status"].upper()} · {doc["sources"]} sources · {doc["counts"].get("patches",0)} patches\n{p}\nSee audit.json for details.')
        if doc.get('status')=='complete':
            try:ws.record_output('manifest',p)
            except Exception as e:self.status.setText(self.status.text()+'\nWorkspace: '+str(e))
        if doc.get('status')=='complete' and dl_jobs.remember_audit(QSettings('ReworkVision','DLRuntime'),p):
            self.status.setText(self.status.text()+'\nSaved as default audited manifest for DL tools.')
    def reject(self):
        if self.thread and self.thread.is_alive():self.stop.set();self.status.setText('Cancelling…');return
        super().reject()
