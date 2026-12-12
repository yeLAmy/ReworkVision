"""Review-only result table. Raw categories stay unchanged; exports verify source hashes."""
import csv,hashlib,json
from pathlib import Path
from PySide6.QtCore import Qt,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QLineEdit,QTableWidget,QTableWidgetItem,QAbstractItemView,QPushButton,QPlainTextEdit,QFileDialog,QMessageBox,QCheckBox,QDialogButtonBox
from language_ui import tr
import compact_inspection as compact
from hybrid_policy import OK,REVIEW,HIGH
FIELDS=(('cell_id','Cell ID'),('orientation','Orientation'),('ml_score','Decision Score (ML)'),('dl_score','DL Score'),('operational_category','Operational ML'),('shadow_candidate','Shadow Result'),('reason','Decision Trace'),('filename','Filename'))
def truth(v):return str(v).lower()=='true'
from shadow_export import export_categories
from PySide6.QtCore import QSettings
class Results(QDialog):
    def __init__(self,parent,folder):
        super().__init__(parent);self.folder=Path(folder);self.setWindowTitle(tr('Inspection results'));self.resize(1150,720)
        with (self.folder/'shadow_results.csv').open(encoding='utf-8-sig',newline='') as f:self.rows=list(csv.DictReader(f))
        l=QVBoxLayout(self);l.addWidget(QLabel(tr('SHADOW ONLY — operational ML results remain unchanged. No automatic release.\nUse approved local images in a dedicated folder; do not select held-out Test data.')))
        h=QHBoxLayout();l.addLayout(h);self.search=QLineEdit();self.search.setPlaceholderText(tr('Search Cell ID'));h.addWidget(self.search,1);self.filter=QComboBox()
        for i,v in enumerate(('All results','Disagreements only','Review / High NG','Errors only')):self.filter.addItem(tr(v),i)
        h.addWidget(self.filter);self.count=QLabel();h.addWidget(self.count)
        self.table=QTableWidget(0,len(FIELDS));self.table.setHorizontalHeaderLabels([tr(label) for _,label in FIELDS]);self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection);self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);self.table.setAlternatingRowColors(True);l.addWidget(self.table,2)
        self.detail=QPlainTextEdit();self.detail.setReadOnly(True);l.addWidget(self.detail,1);b=QHBoxLayout();l.addLayout(b)
        for title,fn in [('Open original',self.open_original),('Export selected originals…',self.export),('Open Result Folder',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))),),('Close',self.accept)]:
            w=QPushButton(tr(title));b.addWidget(w);w.clicked.connect(fn)
        self.search.textChanged.connect(self.refresh);self.filter.currentIndexChanged.connect(self.refresh);self.table.currentCellChanged.connect(self.show_detail);self.table.cellDoubleClicked.connect(lambda *_:self.show_detail());self.refresh()
    def refresh(self,*_):
        q=self.search.text().casefold();mode=self.filter.currentData();self.visible=[r for r in self.rows if q in (r['cell_id']+' '+r['filename']).casefold() and (mode==0 or mode==1 and truth(r['disagreement']) or mode==2 and r['shadow_candidate'] in (REVIEW,HIGH) or mode==3 and (r['ml_error'] or r['dl_error']))]
        self.table.setRowCount(0);self.table.setRowCount(len(self.visible));self.detail.clear()
        for i,r in enumerate(self.visible):
            for j,(key,_) in enumerate(FIELDS):
                v=r.get(key,'');v=tr(v) if key in ('operational_category','shadow_candidate') else v
                self.table.setItem(i,j,QTableWidgetItem(v))
        self.count.setText(f'{len(self.visible)} / {len(self.rows)}');self.table.resizeColumnsToContents()
    def show_detail(self,*_):
        i=self.table.currentRow()
        if 0<=i<len(self.visible):self.detail.setPlainText(json.dumps(self.visible[i],ensure_ascii=False,indent=2))
    def open_original(self):
        i=self.table.currentRow()
        if 0<=i<len(self.visible):QDesktopServices.openUrl(QUrl.fromLocalFile(self.visible[i]['path']))
    def export(self):
        ids=sorted({x.row() for x in self.table.selectedIndexes()});rows=[self.visible[i] for i in ids]
        if not rows:return
        dest=self.folder
        if QMessageBox.question(self,tr('Shadow only'),'Confirm approved local storage. Original source images are not modified.')!=QMessageBox.StandardButton.Yes:return
        settings=QSettings('ReworkVision','Thresholds');d=QDialog(self);d.setWindowTitle(tr('Export settings'));l=QVBoxLayout(d);merge=QCheckBox(tr('Merge Review & High NG'));split=QCheckBox(tr('Separate TOP / BOTTOM'));merge.setChecked(settings.value('export_merge363',False,type=bool));split.setChecked(settings.value('export_split361',True,type=bool));l.addWidget(merge);l.addWidget(split);b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);b.accepted.connect(d.accept);b.rejected.connect(d.reject);l.addWidget(b)
        if not d.exec():return
        settings.setValue('export_merge363',merge.isChecked());settings.setValue('export_split361',split.isChecked())
        result=export_categories(rows,Path(dest)/'flagged_originals',merge.isChecked(),split.isChecked());n=sum(v['copied'] for v in result.values());err=[e for v in result.values() for e in v['errors']]
        QMessageBox.information(self,tr('Inspection results'),f'Exported: {n}\nErrors: {len(err)}\n'+'\n'.join(err[:10]))
