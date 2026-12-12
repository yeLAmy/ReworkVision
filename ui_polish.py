import theme_manager as theme
"""Presentation helpers; no inspection or recipe changes."""
from pathlib import Path
from datetime import datetime
from collections import deque
from html import escape
from PySide6.QtCore import Qt, QSize, QRectF, QObject, QEvent, QTimer, QStandardPaths
from PySide6.QtGui import QPainter,QColor,QPen,QIcon,QPixmap,QTextCursor
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QCheckBox,QTextEdit,QApplication,QDialog,QAbstractButton,QStyle,QDialogButtonBox,QScrollArea,QFormLayout,QFrame,QFileDialog)
ROOT=Path(__file__).resolve().parent

def icon_for(text,widget):
    t=text.casefold().strip(); mapping=[('mark ok','SP_DialogApplyButton'),('mark ng','SP_DialogCancelButton'),('copy','SP_FileIcon'),('clear','SP_DialogResetButton'),('cancel','SP_DialogCancelButton'),('close','SP_DialogCloseButton'),('skip','SP_DialogCancelButton'),('reset','SP_DialogResetButton'),('restore','SP_DialogResetButton'),('reload','SP_BrowserReload'),('reclass','SP_BrowserReload'),('threshold','SP_FileDialogDetailedView'),('recipe','SP_FileDialogDetailedView'),('open','SP_DialogOpenButton'),('browse','SP_DialogOpenButton'),('output','SP_DirIcon'),('export','SP_DialogSaveButton'),('save','SP_DialogSaveButton'),('create','SP_FileDialogNewFolder'),('train','SP_ComputerIcon'),('start train','SP_ComputerIcon'),('run','SP_MediaPlay'),('validation','SP_DialogApplyButton'),('apply','SP_DialogApplyButton'),('ok','SP_DialogApplyButton'),('yes','SP_DialogYesButton'),('no','SP_DialogNoButton'),('hide','SP_TitleBarMinButton'),('show','SP_TitleBarMaxButton')]
    for prefix,name in mapping:
        if t.startswith(prefix):return widget.style().standardIcon(getattr(QStyle.StandardPixmap,name))
    return QIcon()

def polish_button(b):
    t=b.text().strip(' ▾▼⌄▶▸↻⚙'); b.setText(t); b.setIconSize(QSize(16,16))
    if b.icon().isNull():b.setIcon(icon_for(t,b))

def heading(text):
    q=QLabel(text);q.setObjectName('panelHeading');return q

class PolishFilter(QObject):
    def eventFilter(self,obj,event):
        if event.type()==QEvent.Type.Show:
            if isinstance(obj,QPushButton):polish_button(obj)
            if isinstance(obj,QDialog) and not isinstance(obj,QFileDialog) and not obj.property('polished2103'):
                obj.setProperty('polished2103',True); obj.setWindowIcon(QIcon(str(ROOT/'rework.ico')))
                layout=obj.layout()
                if layout is not None:
                    layout.setSpacing(9)
                    if isinstance(layout,QVBoxLayout) and not obj.findChildren(QLabel,'panelHeading'):
                        layout.insertWidget(0,heading(obj.windowTitle().upper()))
                    for b in obj.findChildren(QPushButton):polish_button(b)
                    for bb in obj.findChildren(QDialogButtonBox):
                        for b in bb.buttons():
                            if bb.buttonRole(b) in (QDialogButtonBox.ButtonRole.AcceptRole,QDialogButtonBox.ButtonRole.ApplyRole):b.setObjectName('primary')
                screen=obj.screen().availableGeometry();obj.resize(min(obj.width(),screen.width()-40),min(obj.height(),screen.height()-60))
        return False

def install(app):
    app.setWindowIcon(QIcon(str(ROOT/'rework.ico'))); app._polish2103=PolishFilter(app); app.installEventFilter(app._polish2103)

class ROIPreview(QWidget):
    def __init__(self):
        super().__init__();self.active=set();self.merge=False;self.bottom=False;self.setMinimumSize(170,230)
    def configure(self,active,merge,bottom):self.active=set(active);self.merge=merge;self.bottom=bottom;self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);p.fillRect(self.rect(),QColor('#10161d')); scale=min(self.width()/260,self.height()/380);p.translate((self.width()-260*scale)/2,(self.height()-380*scale)/2);p.scale(scale,scale)
        # Engine ratios: side margin .055 * width; corner half-width .13 * width.
        le,re=45.,215.;span=re-le;m=.055*span;c=.13*span;end=335. if self.bottom else 45.;y0,y1=(10.,end) if self.bottom else (end,370.)
        p.fillRect(QRectF(le,y0,span,y1-y0),QColor('#a7a7a7'));p.fillRect(QRectF(99,end if self.bottom else end-30,62,30),QColor('#c1c1c1'))
        rects={'left':(le-m,y0,2*m,y1-y0),'right':(re-m,y0,2*m,y1-y0),'end_left':(le+.1*span,end-m,.2*span,2*m),'end_right':(le+.7*span,end-m,.2*span,2*m),'corner_left':(le-c,end-c,2*c,2*c),'corner_right':(re-c,end-c,2*c,2*c)}
        for key,rect in rects.items():
            merged=self.merge and key.startswith('corner') and key[7:] in self.active
            if key not in self.active and not merged:continue
            col=QColor('#ffc24f' if key.startswith('corner') and not merged else '#50c9e8');pen=QPen(col,1.7)
            if merged:pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen);fill=QColor(col);fill.setAlpha(40);p.setBrush(fill);p.drawRect(QRectF(*rect))
        p.end()

class Details(QTextEdit):
    def __init__(self):super().__init__();self.setReadOnly(True);self.info={}
    def clear(self):self.info={};super().clear()
    def display(self,info,score):
        self.info=info; self.last_score=score; e=lambda x:escape(str(x if x not in (None,'') else '—'))
        color={'OK Candidate':'#93d3b4','Need Review':'#e5bc76','High NG Candidate':'#ef9399'}.get(info.get('category'),'#dce1e8')
        html=f'<h2 style="margin:4px">{e(info.get("cell_id"))} · {e(info.get("orientation") or info.get("filename_orientation"))}</h2><h2 style="color:{color}"> {e(score)} &nbsp; | &nbsp; {e(info.get("category"))}</h2>'
        groups=[('INSPECTION INFORMATION',['primary_detection','status','decision_mode','classification_reason','human_label','override','model_version','warning','error']),('IMAGE INFORMATION',['captured_at','date','time','code1','code2','tag','view_code','original_status','filename'])]
        for title,keys in groups:
            html+=f'<h4 style="color:#9bc9e9;background:#263b4d">{title}</h4><table width="100%" cellspacing="5">'
            for k in keys:html+=f'<tr><td style="color:#aabac8" width="38%">{e(k.replace("_"," ").title())}</td><td>{e(info.get(k))}</td></tr>'
            html+='</table>'
        self.setHtml(theme.translate(html))
    def appendPlainText(self,text):self.append(escape(text).replace('\n','<br>'))
    def copy_field(self,key):QApplication.clipboard().setText(str(self.info.get(key,'')))

class LiveLog(QTextEdit):
    COLORS={'INFO':'#86b9dc','SUCCESS':'#8bd0af','REVIEW':'#e5bc76','NG':'#ef9399','WARNING':'#e5bc76','ERROR':'#ef9399'}
    MAX_DISK_BYTES=10*1024**2
    MAX_FILES=5
    def __init__(self):
        super().__init__();self.setReadOnly(True);self.document().setMaximumBlockCount(2000);self.entries=deque(maxlen=2000);self.notices=deque(maxlen=250);self.pending=[];self.mode='All';self.auto=True;self.log_path=None;self.disk_error=False;self.render_active=True;self._segment=0
        try:
            folder=Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))/'logs_2108';folder.mkdir(parents=True,exist_ok=True);self.log_path=folder/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log');self._log_root=self.log_path;self.setToolTip(str(self.log_path));self.prune()
        except OSError:self.disk_error=True
        self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.setInterval(500);self.timer.timeout.connect(self.flush)
    def prune(self):
        # Only rotate our dedicated new log directory. No inspection reports or old logs touched.
        if not self.log_path or self.log_path.parent.name!='logs_2108':return
        files=sorted(self.log_path.parent.glob('session_*.log'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        for p in files[self.MAX_FILES:]:
            if p!=self.log_path:p.unlink(missing_ok=True)
    def set_buffer_limit(self,limit):
        self.entries=deque(self.entries,maxlen=limit);self.document().setMaximumBlockCount(limit);self.rebuild()
    def set_render_active(self,active):
        active=bool(active)
        if self.render_active==active:return
        self.render_active=active;self.rebuild()
    def rebuild(self):
        self.timer.stop();self.persist(self.pending);self.pending=[];super().clear()
        if self.render_active:self.render(self.entries)
    def accept_level(self,level):return self.mode=='All' or self.mode==level or self.mode=='Review / NG' and level in ('REVIEW','NG')
    def appendPlainText(self,text,level=None):
        t=str(text);low=t.lower();level=level or ('ERROR' if 'failed' in low or 'error:' in low else 'WARNING' if 'warning' in low or 'skipped' in low else 'SUCCESS' if any(k in low for k in ('complete','saved','finished')) else 'INFO');t=t[:8192]+(' … [truncated]' if len(t)>8192 else '');entry=(datetime.now().strftime('%H:%M:%S'),level,t);self.entries.append(entry);self.pending.append(entry)
        if level in ('WARNING','ERROR'):self.notices.append(entry)
        if len(self.pending)>=256:self.flush()
        elif not self.timer.isActive():self.timer.start()
    def flush(self):
        self.timer.stop();items=self.pending;self.pending=[];self.persist(items)
        if self.render_active:self.render(items)
    def persist(self,items):
        if self.log_path and items:
            try:
                data=''.join(' | '.join(e)+'\n' for e in items).encode('utf-8')
                # 256 x 8 KiB max per batch; rotate before the batch would exceed the segment limit.
                if self.log_path.exists() and self.log_path.stat().st_size+len(data)>self.MAX_DISK_BYTES:
                    self._segment+=1;self.log_path=self._log_root.with_name(self._log_root.stem+f'_{self._segment:03d}.log')
                with self.log_path.open('ab') as f:f.write(data)
                self.prune();self.setToolTip(str(self.log_path))
            except OSError:
                self.disk_error=True;self.setToolTip('Session log write failed; inspection reports remain separate.')
    def render(self,items):
        if not items:return
        scroll=self.verticalScrollBar();old=scroll.value();cursor=QTextCursor(self.document());cursor.movePosition(QTextCursor.MoveOperation.End);cursor.beginEditBlock()
        try:
            for stamp,level,text in items:
                if self.accept_level(level):cursor.insertHtml(theme.translate(f'<span style="color:#899bad">{stamp}</span> &nbsp; <b style="color:{self.COLORS.get(level,"#ddd")}">{level}</b> &nbsp; {escape(text)}'));cursor.insertBlock()
        finally:cursor.endEditBlock()
        scroll.setValue(scroll.maximum() if self.auto else old)
    def set_filter(self,mode):self.mode=mode;self.rebuild()
    def clear_view(self):self.persist(self.pending);self.entries.clear();self.pending=[];super().clear()
    def copy_log(self):QApplication.clipboard().setText('\n'.join(' | '.join(e) for e in self.entries if self.accept_level(e[1])))
