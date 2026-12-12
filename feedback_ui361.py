from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QLineEdit,QPushButton,QFileDialog,QDialogButtonBox,QMessageBox
from PySide6.QtCore import QSettings
import workspace364 as ws
class Dialog(QDialog):
    def __init__(self,parent,count,advanced=False):
        super().__init__(parent);self.setWindowTitle('Additional Training & Dataset Feedback / 추가 학습');self.resize(680,270);l=QVBoxLayout(self);l.addWidget(QLabel(('Advanced ML candidate refit' if advanced else 'Legacy ML candidate refit')));l.addWidget(QLabel(f'{count} manually labeled images. Dataset audit is required; protected holdouts are never copied or trained.'));self.settings=QSettings('ReworkVision','Feedback361');self.fields={}
        for key,title in [('root','Existing Dataset root'),('manifest','Completed audited PatchDataset folder')]:
            l.addWidget(QLabel(title));h=QHBoxLayout();l.addLayout(h);w=QLineEdit(str((ws.dataset_root() if key=='root' else ws.portable('manifest','')) or self.settings.value(key,'')) if ws.active() else self.settings.value(key,''));self.fields[key]=w;h.addWidget(w);b=QPushButton('Browse…');h.addWidget(b);b.clicked.connect(lambda _,w=w,title=title:self.browse(w,title))
        l.addWidget(QLabel('Only successfully trained manually labeled images are copied to Train. Save Recipe As before training a protected baseline.'))
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);b.accepted.connect(self.accept);b.rejected.connect(self.reject);l.addWidget(b)
    def browse(self,w,title):
        p=QFileDialog.getExistingDirectory(self,title,w.text());
        if p:w.setText(p)
    def accept(self):
        self.config={k:w.text().strip() for k,w in self.fields.items()}
        if not all(self.config.values()):QMessageBox.warning(self,'Dataset','Both paths are required.');return
        for k,v in self.config.items():self.settings.setValue(k,v)
        super().accept()
