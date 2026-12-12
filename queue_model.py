"""Compact, virtualized queue: one Python record per row, no cell widgets.
The view requests display roles only for visible cells. Existing record identity
is preserved across sorting and selection; numeric columns sort numerically.
"""
from PySide6.QtCore import Qt, QAbstractTableModel, QModelIndex, Signal, QTimer, QPoint, QItemSelectionModel
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableView, QHeaderView, QAbstractItemView, QFrame
from language_ui import tr
import ui_helpers as ui
import theme_manager as theme
from classification import CATEGORIES

D=Qt.ItemDataRole
class QueueModel(QAbstractTableModel):
    def __init__(self, owner, parent=None):
        super().__init__(parent); self.owner=owner; self.rows=[]; self.headers=list(ui.HEADERS); self.tips=dict(ui.TIPS)
    def set_advanced_header(self,name):
        if self.headers[13]!=name:
            self.headers[13]=name;self.headerDataChanged.emit(Qt.Orientation.Horizontal,13,13)
    def rowCount(self,parent=QModelIndex()):return 0 if parent.isValid() else len(self.rows)
    def columnCount(self,parent=QModelIndex()):return 0 if parent.isValid() else len(self.headers)
    def headerData(self,section,orientation,role=D.DisplayRole):
        if orientation==Qt.Orientation.Horizontal and 0<=section<len(self.headers):
            if role==D.DisplayRole:return tr(self.headers[section])
            if role==D.ToolTipRole:return self.tips.get(section)
        return None
    def data(self,index,role=D.DisplayRole):
        if not index.isValid() or not 0<=index.row()<len(self.rows):return None
        name,values,numbers=self.rows[index.row()]; c=index.column(); value=values[c]
        if role==D.DisplayRole:
            if c==15:return tr(ui.response_label(value,self.owner.records.get(name,{})))
            return tr(value) if c in (2,7) and isinstance(value,str) else value
        if role==D.UserRole:return name
        if role==int(D.UserRole)+1:return numbers.get(c)
        r=self.owner.records.get(name,{})
        if role==D.ToolTipRole and c==13:return tr(ui.advanced_score_name(ui.saved_advanced_kind(r)))+' · '+str(value)
        if role==D.ToolTipRole:return (r.get('classification_reason') if c==7 else r.get('error') or r.get('warning') if c==2 else None) or name
        if role not in (D.ForegroundRole,D.BackgroundRole):return None
        kind=self.owner.row_kind(name); category=r.get('category')
        if c==7 and category in CATEGORIES:
            bg,fg=('#203d34','#a7e6c9') if category==CATEGORIES[0] else ('#493b25','#ffe0a0') if category==CATEGORIES[1] else ('#502b35','#ffd0d7')
        elif kind in ('failed','review'):
            bg,fg=('#502b35','#ffd0d7') if kind=='failed' else ('#493b25','#ffe0a0')
        elif role==D.ForegroundRole and c in ui.SCORE_COLUMNS and c!=14 and kind=='localized' and numbers.get(c) is not None:
            n=numbers[c];limits=self.owner.record_limits(r,c)
            if limits is None:return None
            low,high=limits
            return QColor(theme.color('#ef9399' if n>=high else '#e5bc76' if n>=low else '#a7e6c9'))
        else:return None
        return QColor(theme.color(bg if role==D.BackgroundRole else fg))
    def replace(self,rows):
        self.beginResetModel(); self.rows=rows; self.endResetModel()
    def sort(self,col,order=Qt.SortOrder.AscendingOrder):
        def key(row):
            value=row[2].get(col)
            if col in ui.SCORE_COLUMNS:return (value is not None, value if value is not None else 0.)
            return str(row[1][col]).casefold()
        self.replace(sorted(self.rows,key=key,reverse=order==Qt.SortOrder.DescendingOrder))

class Cell:
    """Transient compatibility handle, not a stored widget."""
    __slots__=('table','row','col')
    def __init__(self,table,row,col):self.table=table;self.row=row;self.col=col
    def text(self):return self.table.store.rows[self.row][1][self.col]
    def data(self,role):
        name,_,numbers=self.table.store.rows[self.row]
        if role==D.UserRole:return name
        if role==int(D.UserRole)+1:return numbers.get(self.col)
        return self.table.store.data(self.table.store.index(self.row,self.col),role)
    def setText(self,text):
        self.table.store.rows[self.row][1][self.col]=str(text);self.table.dirty(self.row)
    def setData(self,role,value):
        if role==int(D.UserRole)+1:
            nums=self.table.store.rows[self.row][2]
            if value is None:nums.pop(self.col,None)
            else:nums[self.col]=value
        self.table.dirty(self.row)

class FrozenColumn(QTableView):
    def __init__(self,table):
        super().__init__(table);self.table=table;self.setModel(table.store);self.setSelectionModel(table.selectionModel());self.setFocusPolicy(Qt.FocusPolicy.NoFocus);self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection);self.setAlternatingRowColors(True);self.setFrameShape(QFrame.Shape.NoFrame);self.verticalHeader().hide();self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel);self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff);self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff);self.horizontalHeader().setSectionsMovable(False);self.horizontalHeader().setSectionsClickable(True);self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed);self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed);self.verticalHeader().setDefaultSectionSize(25)
        for i in range(1,table.columnCount()):self.setColumnHidden(i,True)
        self.horizontalHeader().sectionClicked.connect(lambda _:table.horizontalHeader().sectionClicked.emit(0));self.doubleClicked.connect(lambda idx:table.cellDoubleClicked.emit(idx.row(),0));self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu);self.customContextMenuRequested.connect(self.open_context)
    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.RightButton:
            index=self.indexAt(event.position().toPoint());sm=self.selectionModel();f=QItemSelectionModel.SelectionFlag
            if index.isValid():
                if not sm.isRowSelected(index.row(),index.parent()):sm.select(index,f.ClearAndSelect|f.Rows)
                sm.setCurrentIndex(index,f.NoUpdate)
            event.accept();return
        super().mousePressEvent(event)
    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.RightButton:event.accept();return
        super().mouseReleaseEvent(event)
    def open_context(self,pos):
        # Main viewport x may be horizontally scrolled, but the row is shared.
        self.table.customContextMenuRequested.emit(self.table.viewport().mapFromGlobal(self.viewport().mapToGlobal(pos)))

class QueueTable(QTableView):
    itemSelectionChanged=Signal();currentItemChanged=Signal(object,object);cellDoubleClicked=Signal(int,int)
    def __init__(self,owner):
        super().__init__(owner);self.store=QueueModel(owner,self);self.setModel(self.store);self._dirty=set();self._timer=QTimer(self);self._timer.setSingleShot(True);self._timer.setInterval(500);self._timer.timeout.connect(self.flush)
        self.selectionModel().selectionChanged.connect(lambda *_:self.itemSelectionChanged.emit())
        self.selectionModel().currentChanged.connect(lambda *_:self.currentItemChanged.emit(None,None))
        self.doubleClicked.connect(lambda idx:self.cellDoubleClicked.emit(idx.row(),idx.column()))
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel);self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel);self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed);self.verticalHeader().setDefaultSectionSize(25)
        self.frozen=FrozenColumn(self);self.frozen.hide();self.verticalScrollBar().valueChanged.connect(self.frozen.verticalScrollBar().setValue);self.frozen.verticalScrollBar().valueChanged.connect(self.verticalScrollBar().setValue);self.horizontalScrollBar().valueChanged.connect(lambda _:self.sync_frozen());self.horizontalHeader().sectionResized.connect(lambda *_:self.sync_frozen());self.horizontalHeader().geometriesChanged.connect(self.sync_frozen);self.store.modelReset.connect(self.reset_frozen)
    def reset_frozen(self):
        for i in range(1,self.columnCount()):self.frozen.setColumnHidden(i,True)
        for i in range(self.rowCount()):
            if self.frozen.isRowHidden(i)!=self.isRowHidden(i):self.frozen.setRowHidden(i,self.isRowHidden(i))
        self.sync_frozen()
    def sync_frozen(self):
        if not hasattr(self,'frozen') or getattr(self,'_sync_frozen_busy',False):return
        self._sync_frozen_busy=True
        try:
            width=self.columnWidth(0);self.frozen.setColumnWidth(0,width);self.frozen.horizontalHeader().setFixedHeight(self.horizontalHeader().height());self.frozen.setGeometry(self.viewport().geometry().x(),self.horizontalHeader().geometry().y(),width,self.viewport().height()+self.horizontalHeader().height());self.frozen.verticalScrollBar().setValue(self.verticalScrollBar().value());self.frozen.setVisible(self.horizontalScrollBar().value()>0 and not self.isColumnHidden(0));self.frozen.raise_()
        finally:self._sync_frozen_busy=False
    def resizeEvent(self,event):
        super().resizeEvent(event);self.sync_frozen()
    def setRowHidden(self,row,hide):
        super().setRowHidden(row,hide)
        if hasattr(self,'frozen') and self.frozen.isRowHidden(row)!=hide:self.frozen.setRowHidden(row,hide)
    def scrollTo(self,index,hint=QAbstractItemView.ScrollHint.EnsureVisible):
        if index.isValid() and index.column()==0 and hasattr(self,'frozen'):
            x=self.horizontalScrollBar().value();super().scrollTo(index,hint);self.horizontalScrollBar().setValue(x)
        else:super().scrollTo(index,hint)
    def rowCount(self):return self.store.rowCount()
    def columnCount(self):return self.store.columnCount()
    def item(self,row,col):return Cell(self,row,col) if 0<=row<self.rowCount() and 0<=col<self.columnCount() else None
    def currentRow(self):return self.currentIndex().row()
    def replace(self,rows):self._timer.stop();self._dirty.clear();self.store.replace(rows)
    def sortItems(self,col,order):self._timer.stop();self._dirty.clear();self.store.sort(col,order)
    def scrollToItem(self,item):self.scrollTo(self.store.index(item.row,item.col))
    def dirty(self,row):
        self._dirty.add(row)
        if not self._timer.isActive():self._timer.start()
    def flush(self):
        self._timer.stop();dirty=self._dirty;self._dirty=set()
        if dirty and self.rowCount():
            # One coalesced signal, not 17 per image. Painting is viewport-only.
            lo=max(0,min(dirty));hi=min(self.rowCount()-1,max(dirty))
            if lo<=hi:self.store.dataChanged.emit(self.store.index(lo,0),self.store.index(hi,self.columnCount()-1),[])
    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.RightButton:
            from PySide6.QtCore import QItemSelectionModel
            index=self.indexAt(event.position().toPoint());sm=self.selectionModel();f=QItemSelectionModel.SelectionFlag
            if index.isValid():
                if not sm.isRowSelected(index.row(),index.parent()):sm.select(index,f.ClearAndSelect|f.Rows)
                sm.setCurrentIndex(index,f.NoUpdate)
            event.accept();return
        super().mousePressEvent(event)
    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.RightButton:event.accept();return
        super().mouseReleaseEvent(event)
