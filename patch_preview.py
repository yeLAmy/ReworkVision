"""Bounded, asynchronous original + patch preview. No inspection/model changes."""
import copy,time
from dataclasses import replace
import roi_config
from patch_settings import PatchSettings
from patch_settings_ui import SettingsDialog
from pathlib import Path
import numpy as np
from PySide6.QtCore import QTimer,Qt,QRectF,Signal,QSignalBlocker
from PySide6.QtGui import QImage,QPixmap,QPen,QColor
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QSpinBox,QComboBox,QFileDialog,QSplitter,QGraphicsView,QGraphicsScene,QCheckBox,QWidget,QListView)
from patch_job import SourceJob,LoadedPreviewJob

_active_job=None
TIMEOUT=30

def image_from_gray(a):
    a=np.ascontiguousarray(a);h,w=a.shape
    return QImage(a.tobytes(),w,h,w,QImage.Format.Format_Grayscale8).copy()

class Canvas(QGraphicsView):
    navigated=Signal()
    def __init__(self):
        super().__init__();self.setScene(QGraphicsScene(self));self.pix=None;self.marker=None;self.fitted=True
        self.setBackgroundBrush(QColor('#11151a'));self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMinimumSize(160,180)
    def clear_image(self):
        self.scene().clear();self.pix=None;self.marker=None;self.resetTransform()
    def set_gray(self,a):
        self.clear_image();self.pix=self.scene().addPixmap(QPixmap.fromImage(image_from_gray(a)));self.scene().setSceneRect(self.pix.boundingRect());self.fit_image()
    def fit_image(self):
        if self.pix is not None:self.fitted=True;self.resetTransform();self.fitInView(self.pix,Qt.AspectRatioMode.KeepAspectRatio)
    def zoom(self,factor):
        if self.pix is not None:
            old=self.transform().m11();new=max(.02,min(16.,old*factor));self.fitted=False;self.scale(new/old,new/old)
    def wheelEvent(self,event):
        self.zoom(1.2 if event.angleDelta().y()>0 else 1/1.2);event.accept();self.navigated.emit()
    def mouseReleaseEvent(self,event):
        super().mouseReleaseEvent(event);self.navigated.emit()
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.fitted:self.fit_image()
    def mark(self,p):
        if self.marker is not None:self.scene().removeItem(self.marker);self.marker=None
        if p is not None and self.pix is not None:
            pen=QPen(QColor('#56d6ed'));pen.setWidth(2);pen.setCosmetic(True)
            self.marker=self.scene().addRect(QRectF(p.x,p.y,p.width,p.height),pen);self.marker.setZValue(2)

def bounded_combo():
    combo=QComboBox();combo.setView(QListView(combo));combo.setMaxVisibleItems(10)
    # Disable menu-style popup: some Qt styles ignore maxVisibleItems otherwise.
    combo.setStyleSheet('QComboBox { combobox-popup: 0; }')
    return combo

class Dialog(QDialog):
    def __init__(self,parent,path,cfg,mode):
        super().__init__(parent);self.setWindowTitle('ROI Patch Preview · Experimental');self.resize(1050,690);self.path=None;self.cfg=copy.deepcopy(cfg);self.mode=mode;self.job=None;self.items=[];self.source_data=None;self.stop_reason=None;self.kind=None;self.settings=PatchSettings(tuple(roi_config.groups(cfg)),orientation=mode if mode in ('filename','top','bottom','auto') else 'auto')
        l=QVBoxLayout(self);self.source=QLabel('Choose a MONO-SEPA image');self.source.setWordWrap(True);l.addWidget(self.source)
        r=QHBoxLayout();self.browse=QPushButton('Open Image…');self.browse.clicked.connect(self.choose);r.addWidget(self.browse)
        self.tile=QSpinBox();self.tile.setRange(64,1024);self.tile.setValue(256);self.overlap=QSpinBox();self.overlap.setRange(0,255);self.overlap.setValue(64);self.tile.valueChanged.connect(lambda n:self.overlap.setMaximum(n-1));r.addWidget(QLabel('Tile (px)'));r.addWidget(self.tile);r.addWidget(QLabel('Overlap (px)'));r.addWidget(self.overlap);self.run=QPushButton('Generate Preview');self.run.clicked.connect(self.generate);r.addWidget(self.run);self.advanced=QPushButton('Advanced Settings…');self.advanced.clicked.connect(self.edit_settings);r.addWidget(self.advanced);self.cancel=QPushButton('Cancel');self.cancel.clicked.connect(self.request_cancel);r.addWidget(self.cancel);l.addLayout(r)
        self.status=QLabel('Open an image to preview its original pixels.');self.status.setWordWrap(True);self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);l.addWidget(self.status)
        row=QHBoxLayout();self.prev=QPushButton('Previous');self.next=QPushButton('Next');self.group_combo=bounded_combo();self.combo=bounded_combo();self.group_combo.currentIndexChanged.connect(self.select_group);self.combo.currentIndexChanged.connect(self.display);self.prev.clicked.connect(lambda:self.combo.setCurrentIndex(self.combo.currentIndex()-1));self.next.clicked.connect(lambda:self.combo.setCurrentIndex(self.combo.currentIndex()+1));row.addWidget(QLabel('ROI Group'));row.addWidget(self.group_combo,1);row.addWidget(self.prev);row.addWidget(QLabel('Patch'));row.addWidget(self.combo,2);row.addWidget(self.next);l.addLayout(row)
        split=QSplitter(Qt.Orientation.Horizontal);self.original=Canvas();self.patch=Canvas()
        for title,canvas in [('ORIGINAL IMAGE',self.original),('EXTRACTED PATCH',self.patch)]:
            panel=QWidget();v=QVBoxLayout(panel);v.addWidget(QLabel(title));v.addWidget(canvas,1);split.addWidget(panel)
        split.setStretchFactor(0,1);split.setStretchFactor(1,1);l.addWidget(split,1)
        row=QHBoxLayout();fit=QPushButton('Fit Both');fit.clicked.connect(lambda:(self.original.fit_image(),self.patch.fit_image()));row.addWidget(fit);focus=QPushButton('Focus Patch Location');focus.clicked.connect(self.focus);row.addWidget(focus);self.mask=QCheckBox('Show ROI Mask');self.mask.toggled.connect(lambda _:self.display(self.combo.currentIndex()));row.addWidget(self.mask);self.sync=QCheckBox('Sync pixel zoom / pan');row.addWidget(self.sync);row.addStretch();l.addLayout(row)
        self.original.navigated.connect(lambda:self.sync_view(True));self.patch.navigated.connect(lambda:self.sync_view(False));self.sync.toggled.connect(lambda on:self.sync_view(False) if on else None)
        self.coverage_label=QLabel();self.coverage_label.setWordWrap(True);l.addWidget(self.coverage_label);self.info=QLabel();self.info.setWordWrap(True);l.addWidget(self.info)
        self.timer=QTimer(self);self.timer.setInterval(100);self.timer.timeout.connect(self.poll);self.busy(False);self.nav()
        self.tile.valueChanged.connect(self.settings_changed);self.overlap.valueChanged.connect(self.settings_changed)
        if path:self.load(path)
    def edit_settings(self):
        dlg=SettingsDialog(self,tuple(roi_config.groups(self.cfg)),replace(self.settings,tile=self.tile.value(),overlap=self.overlap.value()))
        if dlg.exec():
            self.settings=dlg.result_settings;self.settings_changed();self.status.setText('Advanced settings applied. Generate Preview again.')
    def settings_changed(self,*_):
        if self.items and not self.job:
            self.clear_patches();self.status.setText('Patch settings changed. Generate Preview again.')
    def sync_view(self,from_original):
        i=self.selected_index()
        if not self.sync.isChecked() or not 0<=i<len(self.items):return
        p=self.items[i];src,dst=(self.original,self.patch) if from_original else (self.patch,self.original)
        if src.pix is None or dst.pix is None:return
        center=src.mapToScene(src.viewport().rect().center());scale=src.transform().m11()
        x=center.x()+(-p.x if from_original else p.x);y=center.y()+(-p.y if from_original else p.y)
        dst.fitted=False;dst.resetTransform();dst.scale(scale,scale);dst.centerOn(x,y)
    def choose(self):
        p,_=QFileDialog.getOpenFileName(self,'Choose image',str(Path(self.path).parent if self.path else Path.home()),'Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)')
        if p:self.load(p)
    def clear_patches(self):
        self.items=[]
        with QSignalBlocker(self.group_combo),QSignalBlocker(self.combo):
            self.group_combo.clear();self.combo.clear()
        self.patch.clear_image();self.original.mark(None);self.info.clear();self.coverage_label.clear();self.nav()
    def busy(self,value):
        for w in (self.browse,self.tile,self.overlap,self.advanced):w.setEnabled(not value)
        self.run.setEnabled(not value and self.source_data is not None);self.cancel.setEnabled(value)
    def nav(self):
        i=self.combo.currentIndex();self.prev.setEnabled(i>0);self.next.setEnabled(0<=i<self.combo.count()-1);self.combo.setEnabled(self.combo.count()>0);self.group_combo.setEnabled(self.group_combo.count()>0)
    def selected_index(self):
        i=self.combo.currentData()
        return i if isinstance(i,int) else -1
    def populate_groups(self):
        counts={}
        for p in self.items:counts[p.group]=counts.get(p.group,0)+1
        labels=dict(zip(roi_config.NAMES,roi_config.LABELS))
        with QSignalBlocker(self.group_combo):
            self.group_combo.clear()
            for group in roi_config.groups(self.cfg):
                if counts.get(group):self.group_combo.addItem(f'{labels[group]} ({counts[group]})',group)
        self.select_group(self.group_combo.currentIndex())
    def select_group(self,_):
        group=self.group_combo.currentData()
        with QSignalBlocker(self.combo):
            self.combo.clear()
            for i,p in enumerate(self.items):
                if p.group==group:self.combo.addItem(f'{self.combo.count()+1} · ({p.x}, {p.y})',i)
        self.display(self.combo.currentIndex())
    def launch(self,job,kind):
        global _active_job
        if self.job:return False
        if _active_job and _active_job.thread.is_alive():
            self.status.setText('Previous preview is still stopping. Retry after it exits, or restart Rework Vision.');return False
        self.stop_reason=None;self.kind=kind;self.job=job;self.busy(True);self.status.setText(job.stage+'… 0.0 s')
        try:_active_job=job;job.start();self.timer.start();return True
        except Exception as e:self.job=None;self.busy(False);self.status.setText(f'Unable to start preview: {e}');return False
    def load(self,path):
        if self.launch(SourceJob(Path(path)),'source'):
            self.path=Path(path);self.source.setText(str(path));self.source_data=None;self.original.clear_image();self.clear_patches()
    def generate(self):
        if self.source_data is None:return
        gray,digest=self.source_data
        if self.launch(LoadedPreviewJob((self.path,gray,digest,copy.deepcopy(self.cfg),self.mode,self.tile.value(),self.overlap.value()),settings=replace(self.settings,tile=self.tile.value(),overlap=self.overlap.value())),'patch'):
            self.clear_patches()
    def request_cancel(self):
        if self.job:
            self.stop_reason='Cancelled';self.job.cancel();self.cancel.setEnabled(False);self.status.setText('Cancelled. Waiting for native operation; you may close this dialog.')
    def poll(self):
        if not self.job:return
        result=self.job.poll();elapsed=time.monotonic()-self.job.started
        if result is None:
            if not self.job.thread.is_alive():result=self.job.poll() or ('error','Preview worker exited without a result.')
            elif self.stop_reason:return
            elif elapsed>=TIMEOUT:
                self.stop_reason='Timed out';self.job.cancel();self.cancel.setEnabled(False);self.status.setText(f'Preview timed out after {TIMEOUT}s during {self.job.stage}. Close dialog or restart if worker does not exit.');return
            else:self.status.setText(f'{self.job.stage}… {elapsed:.1f} s');return
        coverage=getattr(self.job,'coverage',{});self.timer.stop();self.job=None;kind,payload=result
        try:
            if self.stop_reason:self.status.setText(f'{self.stop_reason}. Ready to retry.');return
            if kind!='ok':self.status.setText('Preview failed: '+str(payload).splitlines()[0]);self.status.setToolTip(str(payload));return
            if self.kind=='source':
                self.original.set_gray(payload[0]);self.source_data=payload;self.status.setText(f'Original loaded · {payload[0].shape[1]} × {payload[0].shape[0]} px · {elapsed:.2f} s. Generate Preview to extract patches.')
            else:
                self.coverage_label.setText('ROI coverage: '+' | '.join(f'{g}: {hit/total:.1%} ({n} patches)' if total else f'{g}: no ROI pixels' for g,(total,hit,n) in coverage.items())+(' · WARNING: uncovered ROI pixels' if any(not total or hit<total for total,hit,n in coverage.values()) else ''))
                self.items=payload;self.populate_groups()
                self.status.setText(f'{len(payload)} patches · {elapsed:.2f} s · native pixels · no disk output' if payload else 'No patches found. Check ROI settings.')
        except Exception as e:self.status.setText(f'Preview display failed: {e}')
        finally:self.busy(False)
    def display(self,i):
        self.nav();i=self.selected_index()
        if not 0<=i<len(self.items):return
        try:
            p=self.items[i];a=p.image if not self.mask.isChecked() else np.where(p.mask>0,p.image,0).astype(np.uint8);self.patch.set_gray(a);self.original.mark(p);self.sync_view(False);self.info.setText(f'ROI patch {self.combo.currentIndex()+1}/{self.combo.count()} · Total patch {i+1}/{len(self.items)} · {p.cell_id} · {p.orientation} · {p.group} · {p.width} × {p.height} px · ROI coverage {(p.mask>0).mean():.1%}')
        except Exception as e:self.info.setText(f'Patch rendering failed: {e}')
    def focus(self):
        i=self.selected_index()
        if 0<=i<len(self.items):
            p=self.items[i];self.original.fitted=False;self.original.resetTransform();self.original.fitInView(QRectF(p.x,p.y,p.width,p.height),Qt.AspectRatioMode.KeepAspectRatio);self.original.centerOn(p.x+p.width/2,p.y+p.height/2)
    def done(self,result):
        self.timer.stop()
        if self.job:self.job.cancel();self.job=None
        self.source_data=None;self.items=[];super().done(result)

def show_dialog(parent,path,cfg,mode):Dialog(parent,path,cfg,mode).exec()
