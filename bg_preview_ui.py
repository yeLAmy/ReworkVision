"""Preview original/processed pixels and suppression mask without loading torch."""
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QSpinBox,QFileDialog,QMessageBox,QScrollArea
from PySide6.QtGui import QPixmap,QImage
from PySide6.QtCore import Qt
import cv2
import bg_preprocess as bg
from roi_patches import load_source,extract_loaded
from locate import parse_filename
from pathlib import Path
class Dialog(QDialog):
    def __init__(self,parent,roi):
        super().__init__(parent);self.roi=roi;self.setWindowTitle('Background / Padding Preview · Experimental');self.resize(1150,800);self.path=None;self.gray=None;layout=QVBoxLayout(self);r=QHBoxLayout();layout.addLayout(r)
        b=QPushButton('Open image…');b.clicked.connect(self.open);r.addWidget(b);self.preset=QComboBox();self.preset.addItems(list(bg.PRESETS));self.preset.setCurrentText('BG-03');r.addWidget(self.preset);r.addWidget(QLabel('Protection margin (native px)'));self.margin=QSpinBox();self.margin.setRange(0,256);self.margin.setValue(32);r.addWidget(self.margin);self.pad=QComboBox();self.pad.addItems(['reflect','replicate']);r.addWidget(self.pad);self.info=QLabel('Preview uses fitted geometry from original image. Red marks changed/suppressed pixels. Not a defect map.');self.info.setWordWrap(True);layout.addWidget(self.info)
        r=QHBoxLayout();layout.addLayout(r,1);self.labels=[]
        for title in ('Original','Processed','Suppression overlay'):
            col=QVBoxLayout();col.addWidget(QLabel(title));label=QLabel();label.setAlignment(Qt.AlignmentFlag.AlignCenter);col.addWidget(label,1);r.addLayout(col,1);self.labels.append(label)
        self.patch=QLabel();self.patch.setWordWrap(True);layout.addWidget(self.patch);r=QHBoxLayout();layout.addLayout(r);self.patch_labels=[]
        for title in ('Native ROI tile','Padded input tile'):
            c=QVBoxLayout();c.addWidget(QLabel(title));label=QLabel();c.addWidget(label);r.addLayout(c);self.patch_labels.append(label)
        self.preset.currentTextChanged.connect(self.refresh);self.margin.valueChanged.connect(self.refresh);self.pad.currentTextChanged.connect(self.refresh);self.refresh()
    def open(self):
        p,_=QFileDialog.getOpenFileName(self,'Choose approved local image','','Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)')
        if p:
            try:self.gray,self.digest=load_source(p);self.orientation=parse_filename(Path(p))['filename_orientation'];self.path=p;self.refresh()
            except Exception as e:QMessageBox.warning(self,'Preview',str(e))
    def pix(self,label,arr,w,h):
        arr=cv2.cvtColor(arr,cv2.COLOR_GRAY2RGB) if arr.ndim==2 else cv2.cvtColor(arr,cv2.COLOR_BGR2RGB);a=cv2.resize(arr,(max(1,round(arr.shape[1]*min(w/arr.shape[1],h/arr.shape[0]))),max(1,round(arr.shape[0]*min(w/arr.shape[1],h/arr.shape[0])))),interpolation=cv2.INTER_AREA);label.setPixmap(QPixmap.fromImage(QImage(a.data,a.shape[1],a.shape[0],a.strides[0],QImage.Format.Format_RGB888).copy()))
    def refresh(self,*args):
        preset=self.preset.currentText();self.margin.setEnabled(preset in ('BG-03','BG-06'));self.pad.setEnabled(preset=='BG-06')
        if self.gray is None:return
        try:
            c=bg.config(preset,self.margin.value(),self.pad.currentText() if preset=='BG-06' else None);im,alpha=bg.transform(self.gray,self.orientation,c);overlay=cv2.cvtColor(self.gray,cv2.COLOR_GRAY2BGR);a=alpha.astype('float32')/255*.6;overlay=(overlay*(1-a[...,None])+a[...,None]*[0,0,255]).astype('uint8');
            for l,v in zip(self.labels,(self.gray,im,overlay)):self.pix(l,v,340,380)
            self.info.setText(f'{Path(self.path).name} | {self.orientation} | {c} | modified pixels: {(im!=self.gray).mean():.1%}. Inspect actual protrusions before training.')
            tiles=list(extract_loaded(self.path,self.gray,self.digest,self.roi));p=next((p for p in tiles if p.height%32 or p.width%32),tiles[0]);tile=im[p.y:p.y+p.height,p.x:p.x+p.width];H=max(32,(p.height+31)//32*32);W=max(32,(p.width+31)//32*32);padded=tile[bg.pad_indices(p.height,H,c['padding'])[:,None],bg.pad_indices(p.width,W,c['padding'])[None,:]];self.patch.setText(f'{p.group} example tile: {p.width} × {p.height} → {W} × {H}; ROI mask unchanged. Preview tile uses default 256/64, not a custom manifest.');self.pix(self.patch_labels[0],tile,240,150);self.pix(self.patch_labels[1],padded,240,150)
        except Exception as e:self.info.setText('Preview failed: '+str(e));[l.clear() for l in self.labels+self.patch_labels]
