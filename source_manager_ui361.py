import json
from pathlib import Path
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QPushButton,QListWidget,QListWidgetItem,QFileDialog,QCheckBox,QComboBox,QLabel,QDialogButtonBox,QMessageBox,QInputDialog
from PySide6.QtCore import Qt,QSettings
class Dialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle('Inspection Source Manager / 검사 소스 관리자');self.resize(800,610);self.settings=QSettings('ReworkVision','Sources361');l=QVBoxLayout(self)
        l.addWidget(QLabel('Folders (check = include subfolders) / 폴더 (체크 = 하위 폴더 포함)'));self.folders=QListWidget();l.addWidget(self.folders);self.files=QListWidget();self.exclude=QListWidget()
        def buttons(widget,add,title):
            h=QHBoxLayout();l.addLayout(h);b=QPushButton(title);b.clicked.connect(add);h.addWidget(b);b=QPushButton('Remove selected');b.clicked.connect(lambda: [widget.takeItem(widget.row(x)) for x in widget.selectedItems()]);h.addWidget(b)
        buttons(self.folders,self.add_folder,'Add Folder…');l.addWidget(QLabel('Individual images / 개별 이미지'));l.addWidget(self.files);buttons(self.files,self.add_files,'Add Files…');l.addWidget(QLabel('Excluded folders / 제외 폴더'));l.addWidget(self.exclude);buttons(self.exclude,lambda:self.add_dir(self.exclude),'Exclude Folder…')
        h=QHBoxLayout();l.addLayout(h);self.ext=[]
        for e in ('jpg','jpeg','png','bmp'):
            b=QCheckBox(e.upper());b.setChecked(True);self.ext.append((e,b));h.addWidget(b)
        self.orientation=QComboBox();self.orientation.addItems(['ALL','TOP','BOTTOM']);h.addWidget(self.orientation);self.append=QCheckBox('Append to current queue / 기존 목록 유지');l.addWidget(self.append)
        self.dedup=QCheckBox('Skip identical content for the same Cell ID / view');self.dedup.setChecked(True);l.addWidget(self.dedup)
        h=QHBoxLayout();l.addLayout(h);h.addWidget(QLabel('Saved source presets'));self.preset=QComboBox();h.addWidget(self.preset,1)
        try:self.presets=json.loads(self.settings.value('presets','{}'))
        except (TypeError,ValueError):self.presets={}
        self.preset.addItems(sorted(self.presets))
        for title,action in [('Save',self.save_preset),('Load',self.load_preset),('Delete',self.delete_preset)]:
            b=QPushButton(title);b.clicked.connect(action);h.addWidget(b)
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);b.button(QDialogButtonBox.StandardButton.Ok).setText('Load Images / 이미지 불러오기');b.accepted.connect(self.accept);b.rejected.connect(self.reject);l.addWidget(b)
        try:
            c=getattr(parent,'source_config',None) or json.loads(self.settings.value('config','{}'))
            self.apply(c)
        except (ValueError,TypeError):pass
    def apply(self,c):
        self.folders.clear();self.files.clear();self.exclude.clear()
        for f in c.get('folders',[]):self.insert_folder(f['path'],f['recursive'])
        for p in c.get('files',[]):self.files.addItem(p)
        for p in c.get('exclude',[]):self.exclude.addItem(p)
        for e,b in self.ext:b.setChecked('.'+e in c.get('extensions',['.jpg','.jpeg','.png','.bmp']))
        self.orientation.setCurrentText(c.get('orientation','ALL'));self.dedup.setChecked(c.get('content_dedup',True))
    def save_preset(self):
        name,ok=QInputDialog.getText(self,'Save source preset','Preset name')
        if not ok or not name.strip():return
        name=name.strip()
        if name in self.presets and QMessageBox.question(self,'Replace preset','Replace saved preset?')!=QMessageBox.StandardButton.Yes:return
        self.presets[name]=self.collect();self.persist_presets(name)
    def persist_presets(self,name=''):
        self.settings.setValue('presets',json.dumps(self.presets));self.preset.clear();self.preset.addItems(sorted(self.presets));self.preset.setCurrentText(name)
    def load_preset(self):
        if self.preset.currentText() in self.presets:self.apply(self.presets[self.preset.currentText()])
    def delete_preset(self):
        name=self.preset.currentText()
        if name in self.presets and QMessageBox.question(self,'Delete preset','Delete this preset?')==QMessageBox.StandardButton.Yes:
            del self.presets[name];self.persist_presets()
    def insert_folder(self,p,recursive):
        if any(self.folders.item(i).text()==p for i in range(self.folders.count())):return
        i=QListWidgetItem(p);i.setFlags(i.flags()|Qt.ItemFlag.ItemIsUserCheckable);i.setCheckState(Qt.CheckState.Checked if recursive else Qt.CheckState.Unchecked);self.folders.addItem(i)
    def add_folder(self):
        p=QFileDialog.getExistingDirectory(self,'Add folder');
        if p:self.insert_folder(p,True)
    def add_dir(self,w):
        p=QFileDialog.getExistingDirectory(self,'Select folder');
        if p:w.addItem(p)
    def add_files(self):
        p,_=QFileDialog.getOpenFileNames(self,'Select images','','Images (*.jpg *.jpeg *.png *.bmp)');self.files.addItems(p)
    def collect(self):
        return dict(folders=[dict(path=self.folders.item(i).text(),recursive=self.folders.item(i).checkState()==Qt.CheckState.Checked) for i in range(self.folders.count())],files=[self.files.item(i).text() for i in range(self.files.count())],exclude=[self.exclude.item(i).text() for i in range(self.exclude.count())],extensions=['.'+e for e,b in self.ext if b.isChecked()],orientation=self.orientation.currentText(),content_dedup=self.dedup.isChecked())
    def accept(self):
        self.config=self.collect()
        if not (self.config['folders'] or self.config['files']) or not self.config['extensions']:QMessageBox.warning(self,'Sources','Select sources and file types.');return
        super().accept()
