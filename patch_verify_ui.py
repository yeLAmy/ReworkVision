"""Explicit integration check; no auto-run and no model writes."""
from language_ui import tr
import queue,threading
from PySide6.QtCore import QTimer,QSettings
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QLineEdit,QPushButton,QFileDialog,QPlainTextEdit
import patch_verify
import dl_jobs

class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle('Patch Integration Verification');self.resize(760,420);self.stop=threading.Event();self.q=queue.Queue();self.stage='';self.thread=None
        layout=QVBoxLayout(self);label=QLabel('Select a completed PatchDataset folder. Verify all sources, patch coordinates, pixels, coverage and split isolation. Reports stay on this PC. No training or model changes.');label.setWordWrap(True);layout.addWidget(label)
        row=QHBoxLayout();self.path=QLineEdit(dl_jobs.default_manifest(QSettings('ReworkVision','DLRuntime'),parent.paths.get('exports')) or parent.paths.get('exports'));row.addWidget(self.path);self.browse=QPushButton(tr('Browse…'));self.browse.clicked.connect(self.choose);row.addWidget(self.browse);layout.addLayout(row)
        self.status=QLabel(tr('Ready'));self.status.setWordWrap(True);layout.addWidget(self.status);self.details=QPlainTextEdit();self.details.setReadOnly(True);layout.addWidget(self.details)
        row=QHBoxLayout();self.start=QPushButton('Verify & Benchmark');self.start.clicked.connect(self.begin);row.addWidget(self.start);self.cancel=QPushButton(tr('Cancel'));self.cancel.setEnabled(False);self.cancel.clicked.connect(self.stop.set);row.addWidget(self.cancel);layout.addLayout(row)
        self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
    def choose(self):
        p=QFileDialog.getExistingDirectory(self,'Completed PatchDataset folder',self.path.text())
        if p:self.path.setText(p)
    def begin(self):
        if self.thread and self.thread.is_alive():return
        path=self.path.text().strip()
        if not path:self.status.setText('Select a manifest folder.');return
        self.stop.clear();self.stage='Starting…';self.details.clear();self.start.setEnabled(False);self.path.setEnabled(False);self.browse.setEnabled(False);self.cancel.setEnabled(True)
        def work():
            try:self.q.put(('done',patch_verify.verify(path,lambda s:setattr(self,'stage',s),self.stop.is_set)))
            except Exception as e:self.q.put(('error',str(e)))
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();self.timer.start(500)
    def poll(self):
        self.status.setText(self.stage)
        try:k,v=self.q.get_nowait()
        except queue.Empty:return
        self.timer.stop();self.start.setEnabled(True);self.path.setEnabled(True);self.browse.setEnabled(True);self.cancel.setEnabled(False)
        if k=='error':self.status.setText(v);return
        p,r=v;self.status.setText(r['status'].upper());self.details.setPlainText(f"Images verified: {r['images_verified']}\nPatches verified: {r['patches_verified']}\nElapsed: {r['elapsed_seconds']:.2f} s\nThroughput: {r['images_per_second']:.2f} images/s\nMax sampled app RAM: {r['rss_max_sampled_mib']:.1f} MiB\nError: {r['error'] or 'None'}\nReport: {p}\n\nThis is not a defect detection accuracy test.")
    def reject(self):
        if self.thread and self.thread.is_alive():self.stop.set();self.status.setText('Cancelling…');return
        super().reject()
