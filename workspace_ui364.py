"""Modal workspace manager and background, cancellable local health monitoring."""
import json,queue,threading,uuid,tempfile,shutil
from pathlib import Path
from datetime import datetime
from PySide6.QtCore import Qt,QTimer,QUrl,QObject
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QPushButton,QFileDialog,QMessageBox,QPlainTextEdit,QTableWidget,QTableWidgetItem,QHeaderView,QTabWidget,QWidget,QComboBox,QCheckBox,QDialogButtonBox,QAbstractItemView,QProgressBar,QInputDialog,QApplication)
import workspace364 as ws
import workspace_qt364 as wqt
from comparison_checkpoint import atomic,read

def stamp():return datetime.now().strftime('%Y%m%d_%H%M%S_%f')
def short(s):return str(s or 'Not established')[:12]

class Preview(QDialog):
    def __init__(self,parent,result,dataset=False):
        super().__init__(parent);self.resize(1150,650);self.setWindowTitle('Review Changes & Recommendations / 변경 검토');self.selected=[];self.dataset=dataset;self.result=result;v=QVBoxLayout(self)
        title=QLabel(f"Eligible safe changes: {result.get('eligible',0)} · No automatic delete/overwrite of images.\n"+result.get('blocked',''));title.setWordWrap(True);v.addWidget(title)
        self.table=QTableWidget(0,5 if dataset else 2);self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);self.table.setHorizontalHeaderLabels(['Apply','Change','Relative path','Local / Incoming','Recommendation'] if dataset else ['Relative path','Action']);v.addWidget(self.table)
        for i,x in enumerate(result.get('changes',[])):
            self.table.insertRow(i)
            if dataset:
                c=QTableWidgetItem();c.setFlags(Qt.ItemFlag.ItemIsEnabled|(Qt.ItemFlag.ItemIsUserCheckable if x.get('safe') else Qt.ItemFlag.NoItemFlags));c.setCheckState(Qt.CheckState.Checked if x.get('safe') else Qt.CheckState.Unchecked);self.table.setItem(i,0,c)
                def info(r):return '—' if not r else f"{r['label']} · {r['orientation']} · {r['sha256'][:10]}"
                values=[x['type'],x['path'],info(x.get('local'))+' / '+info(x.get('incoming')),x['recommendation']]
                for j,a in enumerate(values,1):self.table.setItem(i,j,QTableWidgetItem(str(a)))
            else:
                self.table.setItem(i,0,QTableWidgetItem(x['path']));self.table.setItem(i,1,QTableWidgetItem(x['type']))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive);self.table.horizontalHeader().setStretchLastSection(True)
        if dataset:self.table.setColumnWidth(0,55);self.table.setColumnWidth(1,180);self.table.setColumnWidth(2,450);self.table.setColumnWidth(3,200)
        else:self.table.setColumnWidth(0,650)
        if result.get('issues'):
            text=QLabel(f"Local data issues: {len(result['issues'])}. Existing conflicts are not silently repaired.");v.addWidget(text)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);v.addWidget(buttons);buttons.button(QDialogButtonBox.StandardButton.Apply).setText('Apply selected safe changes' if dataset else 'Import eligible files');buttons.button(QDialogButtonBox.StandardButton.Apply).setEnabled(not result.get('blocked'));buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.accept);buttons.rejected.connect(self.reject)
    def accept(self):
        if self.dataset:self.selected=[x['path'] for i,x in enumerate(self.result.get('changes',[])) if x.get('safe') and self.table.item(i,0).checkState()==Qt.CheckState.Checked]
        super().accept()

class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.parent_window=parent;self.setWindowTitle('Portable Workspace & Dataset Manager / 통합 작업환경');self.resize(1080,760);self.worker=None;self.q=queue.Queue();self.stage='Ready';self.callback=None;self.stop=threading.Event();self.buttons=[];self.pending_temp=None
        v=QVBoxLayout(self);self.head=QLabel();self.head.setWordWrap(True);v.addWidget(self.head);tabs=QTabWidget();v.addWidget(tabs,2)
        setup=QWidget();sl=QVBoxLayout(setup);tabs.addTab(setup,'Workspace & Resources')
        self.button_row(sl,[('Create Workspace…',self.create),('Open Workspace…',self.open),('Open Folder',self.folder),('Migrate Saved Resources',self.migrate)])
        self.roles=QComboBox();self.roles.addItems(list(ws.ROLES));form=QFormLayout();sl.addLayout(form);h=QHBoxLayout();h.addWidget(self.roles,1);b=QPushButton('Import / Select Resource…');b.clicked.connect(self.resource);h.addWidget(b);self.buttons.append(b);form.addRow('Resource type',h)
        self.res=QTableWidget(0,3);self.res.setHorizontalHeaderLabels(['Resource','Status','Location']);self.res.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);self.res.horizontalHeader().setStretchLastSection(True);self.res.setColumnWidth(0,180);self.res.setColumnWidth(1,120);sl.addWidget(self.res,1)
        self.button_row(sl,[('Scan / Verify Resources',self.scan_resources),('Consolidate Verified Resources',self.consolidate_resources),('Open Common Weights',self.open_weights)])
        self.resource_report=None;self.resource_workspace=None
        self.hardware=QLabel();self.hardware.setWordWrap(True);sl.addWidget(self.hardware)
        dataset=QWidget();dl=QVBoxLayout(dataset);tabs.addTab(dataset,'Dataset Health & Sync');self.dataset_label=QLabel();self.dataset_label.setWordWrap(True);dl.addWidget(self.dataset_label)
        self.button_row(dl,[('Link Existing Dataset…',lambda:self.link(False)),('Link Managed Dataset…',lambda:self.link(True)),('Scan Changes (Quick)',lambda:self.scan(False)),('Full Hash Audit',lambda:self.scan(True))])
        self.button_row(dl,[('Establish Shared Baseline',self.establish),('Export Manifest Only…',lambda:self.dataset_export(True)),('Export Dataset Update…',lambda:self.dataset_export(False)),('Preview / Import Dataset…',self.dataset_import)])
        self.button_row(dl,[('Acknowledge Matching Peer Revision…',self.ack),('Open Sync Packages',self.sync_folder)])
        self.health_text=QPlainTextEdit();self.health_text.setReadOnly(True);dl.addWidget(self.health_text,1);dl.addWidget(QLabel('Safe additions only. Modified, relabeled, missing, duplicate or protected images remain for manual review.'))
        transfer=QWidget();tl=QVBoxLayout(transfer);tabs.addTab(transfer,'Transfer & Backup');tf=QFormLayout();tl.addLayout(tf);self.profile=QComboBox();self.profile.addItem('Deployment — model/resources only','deployment');self.profile.addItem('Full Workspace — includes inspection and validation records','full');tf.addRow('Transfer profile',self.profile)
        self.dataset_mode=QComboBox();self.dataset_mode.addItem('No dataset package','none');self.dataset_mode.addItem('Manifest only (first link / comparison)','manifest');self.dataset_mode.addItem('Changed training images + manifest','delta');tf.addRow('Include dataset',self.dataset_mode)
        self.incremental=QCheckBox('Incremental workspace: compare receiving PC inventory');tf.addRow(self.incremental)
        self.button_row(tl,[('Export Receiver Inventory…',self.inventory),('Export Workspace Update…',self.transfer),('Preview / Import Workspace…',self.transfer_import)])
        note=QLabel('First PC: create and register once. Second PC: import into an empty folder (same workspace ID), link its existing dataset, then import the dataset manifest. Do not create an unrelated workspace.\nRaw linked datasets, runtime installations and machine-local path settings are not copied. Historical records may contain original source paths. Use approved company transfer channels only. Close all other Rework Vision sessions.');note.setWordWrap(True);tl.addWidget(note);tl.addStretch(1)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);v.addWidget(self.log,1);self.status=QLabel('Ready');self.status.setWordWrap(True);v.addWidget(self.status);self.progress=QProgressBar();self.progress.setRange(0,1);v.addWidget(self.progress);h=QHBoxLayout();v.addLayout(h);self.cancel=QPushButton('Cancel scan');self.cancel.clicked.connect(self.stop.set);self.cancel.setEnabled(False);h.addWidget(self.cancel);close=QPushButton('Close');close.clicked.connect(self.reject);h.addWidget(close)
        self.timer=QTimer(self);self.timer.timeout.connect(self.poll);self.refresh();
    def button_row(self,l,items):
        h=QHBoxLayout();l.addLayout(h)
        for title,fn in items:
            b=QPushButton(title);b.clicked.connect(fn);h.addWidget(b);self.buttons.append(b)
    def w(self):
        w=ws.active()
        if not w:raise ValueError('Create or open a workspace first')
        return w
    def root(self):
        r=ws.dataset_root(self.w())
        if not r:raise ValueError('Link your existing Dataset root first')
        return r
    def guarded(self,fn):
        try:return fn()
        except Exception as e:QMessageBox.warning(self,'Workspace',str(e))
    def refresh(self):
        w=ws.active();r=ws.dataset_root(w) if w else None;self.head.setText(f'Active Workspace: {w or "Not configured"}\nWorkspace ID: {short(ws.workspace_id(w)) if w else "—"}')
        if w:
            try:
                s=ws.state(w);self.dataset_label.setText(f'Local dataset: {r or "Not linked"}\nDataset ID: {short(s.get("dataset_id"))} · Common revision: {short(s.get("common"))} · Current: {short(s.get("current"))}')
                p=w/'03_Datasets'/'last_health.json'
                if p.is_file():self.show_health(read(p))
            except Exception as e:self.dataset_label.setText(str(e))
        else:self.dataset_label.setText('Link a dataset after creating or importing a workspace.')
        self.res.setRowCount(len(ws.ROLES))
        for i,role in enumerate(ws.ROLES):
            try:p=ws.discover(w,role) if w else None
            except Exception:p=None
            for j,v in enumerate([role,'Detected' if p else 'Not selected',str(p or '')]):self.res.setItem(i,j,QTableWidgetItem(v))
        try:
            import hardware_policy
            h=hardware_policy.detect(w or Path.home(),gpu=False);rec=hardware_policy.recommend(h);self.hardware.setText(f"Local hardware: {h['cpu']} · {h['ram_total']/2**30:.1f} GiB · CPU threads {rec['threads']} · patch batch {rec['batch']}. CUDA runtime remains machine-local; verified runtime is chosen in DL tools.")
        except Exception:self.hardware.setText('Local hardware detection unavailable')
    def switch_allowed(self):
        if self.parent_window.busy() or self.parent_window.files:raise ValueError('Finish the current job and restart with an empty image queue before switching workspaces.')
        if not self.parent_window.confirm_discard():raise ValueError('Workspace switch cancelled')
    def activated(self,w):
        ws.open_workspace(w);wqt.update_resource_settings(w);wqt.apply_preferences(self.parent_window);self.parent_window.output=Path(self.parent_window.paths.get('results'));self.parent_window.update_paths();self.parent_window.startup_default_recipe();self.refresh()
    def create(self):
        def f():
            self.switch_allowed();p=QFileDialog.getExistingDirectory(self,'Select a new empty workspace folder')
            if p:
                if any(Path(p).iterdir()):raise ValueError('Select an empty folder, or use Open Workspace for an existing one.')
                self.activated(ws.create(p))
        self.guarded(f)
    def open(self):
        def f():
            self.switch_allowed();p=QFileDialog.getExistingDirectory(self,'Select existing Workspace folder (workspace.json)')
            if p:self.activated(p)
        self.guarded(f)
    def folder(self):self.guarded(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.w()))))
    def sync_folder(self):self.guarded(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.w()/'03_Datasets'/'Sync_Packages'))))
    def link(self,managed):
        def f():
            w=self.w();p=QFileDialog.getExistingDirectory(self,'Select existing Dataset root',str(ws.dataset_root(w) or (w/'03_Datasets' if managed else Path.home())))
            if p:
                ws.link(w,p,managed)
                from PySide6.QtCore import QSettings
                store=QSettings('ReworkVision','WorkspacePaths_'+ws.workspace_id(w))
                for key in ('training_ok','training_ng','validation_ok','validation_ng','testing_ok','testing_ng'):store.remove(key)
                store.sync();wqt.update_resource_settings(w);self.refresh();self.scan(True)
        self.guarded(f)
    def work(self,fn,callback=None,cancellable=False):
        if self.worker and self.worker.is_alive():return
        self.callback=callback;self.stage='Starting…';self.stop.clear();self.progress.setRange(0,0);self.cancel.setEnabled(cancellable)
        for b in self.buttons:b.setEnabled(False)
        def job():
            try:self.q.put((True,fn(lambda s:setattr(self,'stage',s))))
            except Exception as e:self.q.put((False,str(e)))
        self.worker=threading.Thread(target=job,daemon=True);self.worker.start();self.timer.start(200)
    def poll(self):
        self.status.setText(self.stage)
        try:ok,r=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.worker=None;self.progress.setRange(0,1);self.progress.setValue(1 if ok else 0);self.cancel.setEnabled(False)
        for b in self.buttons:b.setEnabled(True)
        self.status.setText('Complete' if ok else 'Failed');self.log.setPlainText(json.dumps(r,indent=2,ensure_ascii=False,default=str) if not isinstance(r,str) else r);self.refresh()
        cb=self.callback;self.callback=None
        if ok and cb:self.guarded(lambda:cb(r))
        elif not ok:QMessageBox.warning(self,'Workspace',str(r))
    def show_health(self,r):
        counts=r.get('counts',{});changes=r.get('changes',[]);issues=r.get('issues',[])
        self.health_text.setPlainText(f"Images: {r.get('images',0):,} · Size: {r.get('bytes',0)/1024**3:.2f} GiB\nRevision: {r.get('revision','')}\n"+json.dumps(counts,ensure_ascii=False)+'\n\n'+ '\n'.join(f"{x['type']} · {x['path']}\n  {x['recommendation']}" for x in changes[:1000])+'\n\nIssues:\n'+'\n'.join(json.dumps(x,ensure_ascii=False) for x in issues[:1000]))
    def scan(self,full):
        def f():
            w,r=self.w(),self.root()
            def run(progress):
                result=ws.health(w,r,full,progress,self.stop.is_set);atomic(w/'03_Datasets'/'last_health.json',result);return result
            self.work(run,self.show_health,True)
        self.guarded(f)
    def establish(self):
        def f():
            w,r=self.w(),self.root()
            if QMessageBox.question(self,'Baseline','Establish the first PC common dataset revision? This records exact file hashes, not training approval. Do this on the first PC only. The second PC imports its manifest.')!=QMessageBox.StandardButton.Yes:return
            self.work(lambda p:ws.establish(w,r,p),self.show_health)
        self.guarded(f)
    def scan_resources(self):
        def f():
            w=self.w();self.resource_report=None;self.resource_workspace=None
            self.work(lambda p:wqt.resource_scan(w,p),lambda r:self.show_resource_report(w,r))
        self.guarded(f)
    def show_resource_report(self,w,r):
        self.resource_report=r;self.resource_workspace=str(w);self.res.setRowCount(len(ws.ROLES))
        for i,role in enumerate(ws.ROLES):
            item=r.get(role)
            if not item:continue
            c=item.get('choice') or {};status=item['status']
            if item['duplicates']:status+=f" · {item['duplicates']} duplicate(s)"
            if item['alternatives'] or item['invalid']:status+=' · alternatives need review'
            for j,value in enumerate((role,status,c.get('path') or item.get('binding',''))):
                cell=QTableWidgetItem(str(value));cell.setToolTip(item['recommendation']);self.res.setItem(i,j,cell)
        self.log.setPlainText(json.dumps(r,indent=2,ensure_ascii=False))
    def consolidate_resources(self):
        def f():
            w=self.w()
            if not self.resource_report or self.resource_workspace!=str(w):raise ValueError('Run Scan / Verify Resources first.')
            if QMessageBox.question(self,'Consolidate resources','Copy and register verified resources only? Original files are preserved, and active model selections are not changed. Conflicts require manual review.')!=QMessageBox.StandardButton.Yes:return
            import resource_center3642 as rc
            report=self.resource_report;self.resource_report=None
            self.work(lambda p:rc.consolidate(w,report,p),lambda _:self.after_resources(w))
        self.guarded(f)
    def open_weights(self):
        self.guarded(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.w()/'07_Resources'/'Pretrained_Weights'))))
    def migrate(self):
        def f():
            w=self.w()
            if QMessageBox.question(self,'Migrate saved resources','Copy existing approved local resources from prior Rework Vision settings? Originals are retained. Review teacher/model paths before any company transfer.')!=QMessageBox.StandardButton.Yes:return
            # Read QSettings from the UI thread; use worker for copying (QSettings creates its own instances).
            self.work(lambda p:wqt.import_saved(self.parent_window,w,p),lambda _:self.after_resources(w))
        self.guarded(f)
    def resource(self):
        def f():
            w=self.w();role=self.roles.currentText();p=QFileDialog.getOpenFileName(self,'Select approved resource','','Recipe / Weights (*.vision *.pth)')[0] if role in ('recipe','weights','teacher_small','teacher_medium') else QFileDialog.getExistingDirectory(self,'Select existing resource folder')
            if p:
                self.work(lambda progress:str(ws.adopt(w,role,p,progress)),lambda _:self.after_resources(w))
        self.guarded(f)
    def after_resources(self,w):
        wqt.update_resource_settings(w);self.refresh()
    def save_zip(self,name):return QFileDialog.getSaveFileName(self,'Choose new package',name,'ZIP (*.zip)')[0]
    def dataset_export(self,manifest_only):
        def f():
            w,r=self.w(),self.root();out=self.save_zip(str(w/'03_Datasets'/'Sync_Packages'/('Dataset_'+('Manifest_' if manifest_only else 'Update_')+stamp()+'.zip')))
            if out and QMessageBox.question(self,'Approved transfer','Confirm this data/manifest is approved for transfer under company policy.')==QMessageBox.StandardButton.Yes:self.work(lambda p:str(ws.export_dataset(w,r,out,p,manifest_only)))
        self.guarded(f)
    def dataset_import(self,pkg=None):
        def f():
            w,r=self.w(),self.root();path=pkg if isinstance(pkg,(str,Path)) else QFileDialog.getOpenFileName(self,'Select dataset update or manifest',str(w/'03_Datasets'/'Sync_Packages'),'ZIP (*.zip)')[0]
            if path:self.work(lambda p:ws.import_dataset(w,r,path,False,p),lambda result:self.dataset_preview(w,r,path,result))
        self.guarded(f)
    def dataset_preview(self,w,r,path,result):
        d=Preview(self,result,True)
        if d.exec():self.work(lambda p:ws.import_dataset(w,r,path,True,p,d.selected),lambda _:self.scan(False))
    def ack(self):
        def f():
            w,r=self.w(),self.root();path=QFileDialog.getOpenFileName(self,'Choose peer Dataset Manifest ZIP','','ZIP (*.zip)')[0]
            if path:self.work(lambda p:ws.acknowledge(w,r,path,p))
        self.guarded(f)
    def inventory(self):
        def f():
            w=self.w();profile=self.profile.currentData();out=self.save_zip(str(w/'03_Datasets'/'Sync_Packages'/('Receiver_Inventory_'+stamp()+'.zip')))
            if out:
                wqt.save_preferences(self.parent_window);self.work(lambda p:str(ws.workspace_inventory_package(w,out,profile,p)))
        self.guarded(f)
    def transfer(self):
        def f():
            w=self.w();profile=self.profile.currentData();mode=self.dataset_mode.currentData();reference=None
            if self.incremental.isChecked():
                reference=QFileDialog.getOpenFileName(self,'Select receiver inventory','','ZIP (*.zip)')[0]
                if not reference:return
            out=self.save_zip(str(w/'03_Datasets'/'Sync_Packages'/('Workspace_Update_'+stamp()+'.zip')))
            if not out:return
            if QMessageBox.question(self,'Approved transfer','Confirm all selected models, images and records may be transferred under your company policy. No network upload is performed.')!=QMessageBox.StandardButton.Yes:return
            wqt.save_preferences(self.parent_window);root=ws.dataset_root(w);self.work(lambda p:str(ws.export_bundle(w,root,out,profile,reference,mode,p)))
        self.guarded(f)
    def transfer_import(self):
        def f():
            path=QFileDialog.getOpenFileName(self,'Choose Workspace Update ZIP','','ZIP (*.zip)')[0]
            if not path:return
            z,m=ws.open_package(path)
            with z:kind=m.get('kind');wid=m.get('workspace_id')
            if kind not in ('workspace','bundle'):raise ValueError('Select Workspace Update (not Dataset Update or Inventory)')
            w=ws.active()
            if not w or ws.workspace_id(w)!=wid:
                self.switch_allowed();p=QFileDialog.getExistingDirectory(self,'Choose empty destination or matching workspace folder')
                if not p:return
                w=Path(p)
            else:
                self.switch_allowed();wqt.save_preferences(self.parent_window)
            temp=tempfile.TemporaryDirectory(prefix='rv_bundle_');self.pending_temp=temp
            def prepare(progress):
                a,b=ws.unpack_bundle(path,temp.name) if kind=='bundle' else (Path(path),None)
                return (str(a),str(b) if b else None,ws.import_workspace(w,a,False,progress))
            self.work(prepare,lambda r:self.transfer_preview(w,*r))
        self.guarded(f)
    def transfer_preview(self,w,a,b,report):
        d=Preview(self,report)
        if not d.exec():self.cleanup();return
        def run(progress):
            result=ws.import_workspace(w,a,True,progress)
            if b:
                target=Path(w)/'03_Datasets'/'Sync_Packages'/('Incoming_Dataset_'+stamp()+'.zip');ws.publish(Path(b),target);result['dataset_package']=str(target)
            return result
        self.work(run,lambda r:self.after_transfer(w,r))
    def after_transfer(self,w,r):
        self.cleanup();self.activated(w)
        if r.get('dataset_package'):
            if ws.dataset_root(w) and QMessageBox.question(self,'Dataset package','Review incoming dataset manifest and safe additions now?')==QMessageBox.StandardButton.Yes:self.dataset_import(r['dataset_package'])
            else:QMessageBox.information(self,'Dataset package','Dataset package saved in Sync_Packages. Link the existing local dataset and use Preview / Import Dataset.')
    def cleanup(self):
        if self.pending_temp:self.pending_temp.cleanup();self.pending_temp=None
    def reject(self):
        if self.worker and self.worker.is_alive():self.stop.set();return
        self.cleanup();super().reject()
    def closeEvent(self,event):
        if self.worker and self.worker.is_alive():self.stop.set();event.ignore();return
        self.cleanup();super().closeEvent(event)

class Monitor(QObject):
    """Local automatic quick checks at startup and every five minutes while idle."""
    def __init__(self,parent):
        super().__init__(parent);self.parent_window=parent;self.q=queue.Queue();self.worker=None;self.stop=threading.Event();self.last=None;self.timer=QTimer(self);self.timer.timeout.connect(self.kick);self.timer.start(300000);self.poller=QTimer(self);self.poller.timeout.connect(self.poll);QTimer.singleShot(1800,self.kick)
    def kick(self):
        if self.worker and self.worker.is_alive() or self.parent_window.busy() or QApplication.activeModalWidget():return
        w=ws.active();root=ws.dataset_root(w) if w else None
        if not root:return
        self.stop.clear()
        def run():
            try:
                r=ws.health(w,root,False,stop=self.stop.is_set);atomic(w/'03_Datasets'/'last_health.json',r);self.q.put((str(w),r,None))
            except Exception as e:self.q.put((str(w),None,str(e)))
        self.worker=threading.Thread(target=run,daemon=True);self.worker.start();self.poller.start(300)
    def poll(self):
        try:w,r,e=self.q.get_nowait()
        except queue.Empty:return
        self.poller.stop()
        if str(ws.active())!=w:return
        if e:self.parent_window.say('Dataset health check: '+e);return
        k=(w,r['revision'],r['common'])
        if k!=self.last:
            self.last=k;message=f"Dataset Health: {r['images']:,} images · {len(r['changes'])} changes · {len(r['issues'])} issues. Workspace → Manager for recommendations.";self.parent_window.say(message);self.parent_window.statusBar().showMessage(message,15000)
    def close(self):self.stop.set();self.timer.stop();self.poller.stop()
