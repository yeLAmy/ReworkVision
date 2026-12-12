"""Read-only validation analysis window."""
from language_ui import tr
import csv
from pathlib import Path
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QDoubleSpinBox,QTableWidget,QTableWidgetItem,QHeaderView,QAbstractItemView,QTabWidget,QFileDialog,QMessageBox)
from PySide6.QtCore import Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
import optimizer as opt

def open_optimizer(parent):
    folder=QFileDialog.getExistingDirectory(parent,'Choose completed validation report folder',str(parent.settings.value('last_validation','') or parent.paths.start('reports')))
    if not folder:return
    try:rows,m=opt.load(folder)
    except Exception as e:QMessageBox.warning(parent,'Invalid report',str(e));return
    d=QDialog(parent);d.setWindowTitle('Validation Optimizer · experimental');d.resize(1050,720);v=QVBoxLayout(d)
    title=QLabel('VALIDATION OPTIMIZER  |  '+m['recipe_name']+' · '+str(len(rows))+' images');title.setObjectName('panelHeading');v.addWidget(title)
    note=QLabel('Offline score replay only. No images re-inspected and no recipe changed. Same validation set is not independent evidence.');note.setWordWrap(True);v.addWidget(note)
    controls=QHBoxLayout();v.addLayout(controls);kind=QComboBox();mode=QComboBox()
    for k,n in [('legacy','Existing ML'),('lr','Logistic Regression'),('rf','Random Forest'),('xgb','XGBoost')]:
        if k+'_category' in m['comparison'] or k=='legacy':kind.addItem(n,k)
    kind.setCurrentIndex(max(0,kind.findData(m['advanced_settings']['model_type'])))
    for k,n in [('single','Single model'),('ensemble','Existing + selected (conservative)'),('rf_xgb','RF + XGB (experimental)'),('hybrid','Hybrid replay')]:mode.addItem(n,k)
    lo=QDoubleSpinBox();hi=QDoubleSpinBox()
    for b,x in [(lo,m['settings']['low']),(hi,m['settings']['high'])]:b.setRange(0,1);b.setDecimals(4);b.setSingleStep(.01);b.setValue(x)
    for label,w in [('Model',kind),('Mode',mode),('Normal',lo),('High NG',hi)]:controls.addWidget(QLabel(label));controls.addWidget(w)
    def reset_thresholds():
        a,b=m['advanced_settings'].get('model_thresholds',{}).get(kind.currentData(),(m['settings']['low'],m['settings']['high']));lo.setValue(a);hi.setValue(b)
    kind.currentIndexChanged.connect(reset_thresholds);reset_thresholds()
    run=QPushButton('Simulate');controls.addWidget(run);summary=QLabel();summary.setWordWrap(True);v.addWidget(summary)
    tabs=QTabWidget();v.addWidget(tabs,1);tables={};data={}
    for name in ['Threshold sweep','Geometry combinations','Critical NG','Cell pairs','Model disagreement']:
        t=QTableWidget();t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);tabs.addTab(t,name);tables[name]=t
    def show(name,records):
        data[name]=records;t=tables[name];t.setSortingEnabled(False);t.clear();keys=list(records[0]) if records else [];t.setColumnCount(len(keys));t.setHorizontalHeaderLabels(keys);t.setRowCount(len(records))
        for i,r in enumerate(records):
            for j,k in enumerate(keys):
                value=r[k];item=QTableWidgetItem();item.setData(Qt.ItemDataRole.DisplayRole,value if isinstance(value,(int,float)) else str(value or ''));t.setItem(i,j,item)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);t.setSortingEnabled(True)
    def refresh():
        k=kind.currentData();md=mode.currentData();a,b=lo.value(),hi.value()
        if a>=b:QMessageBox.warning(d,'Invalid thresholds','Normal must be below High NG.');return
        if (md=='rf_xgb' and (k not in ('rf','xgb') or not all(x+'_category' in m['comparison'] for x in ('rf','xgb')))) or (md!='single' and k=='legacy'):QMessageBox.warning(d,'Invalid mode','Choose a compatible advanced model.');return
        try:
            result=opt.summarize(rows,[opt.simulate(r,m,md,k,a,b) for r in rows]);summary.setText(' · '.join(f'{x}: {y}' for x,y in result.items()))
            show('Threshold sweep',sorted(opt.sweep(rows,m,k,md),key=lambda r:(r['ng_missed'],r['manual'],r['ok_high'])))
            show('Geometry combinations',sorted(opt.geometry(rows,m,k,a,b),key=lambda r:(r['ng_missed'],r['manual'],r['ok_high'])) if k!='legacy' else [])
            show('Critical NG',opt.critical(rows,m,k,a,b,md));show('Cell pairs',opt.pairs(rows))
            show('Model disagreement',[dict(cell_id=r['cell_id'],orientation=r['orientation'],actual=r['actual'],rf=r['rf_category'],xgb=r['xgb_category'],legacy=r['legacy_category'],source=r['source']) for r in rows if r['rf_category']!=r['xgb_category'] or r['legacy_category']!=r['xgb_category']])
        except Exception as e:QMessageBox.warning(d,'Simulation failed',str(e))
    def export():
        records=data.get(tabs.tabText(tabs.currentIndex()),[])
        if not records:return
        path,_=QFileDialog.getSaveFileName(d,'Export simulation',parent.paths.save_start('exports','simulation.csv'),'CSV (*.csv)')
        if path:
            try:
                with open(path,'w',encoding='utf-8-sig',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
            except OSError as e:QMessageBox.warning(d,'Export failed',str(e))
    def open_source(row,col):
        t=tabs.currentWidget();headers=[t.horizontalHeaderItem(i).text() for i in range(t.columnCount())];p=t.item(row,headers.index('source')).text() if 'source' in headers else ''
        if p and Path(p).is_file():QDesktopServices.openUrl(QUrl.fromLocalFile(p))
        elif p:QMessageBox.information(d,'Source unavailable','Original image path is not accessible. Use Cell ID to locate it.')
    for t in tables.values():t.cellDoubleClicked.connect(open_source)
    actions=QHBoxLayout();v.addLayout(actions);save=QPushButton('Export current table');save.clicked.connect(export);actions.addWidget(save);actions.addStretch();close=QPushButton(tr('Close'));close.clicked.connect(d.accept);actions.addWidget(close);run.clicked.connect(refresh);refresh();d.exec()
