"""Latest-only preview worker. Full-resolution arrays are never queued for every row."""
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
import compact_inspection as compact
class PreviewWorker(QThread):
    ready=Signal(object,object,str)
    def __init__(self,key,path,row,geom,flags,opacity,parent=None,cached=None):
        super().__init__(parent);self.key=key;self.path=path;self.row=row;self.geom=geom;self.flags=flags;self.opacity=opacity;self.cached=cached
    def run(self):
        try:
            if self.cached is not None:
                compact.source_bytes(self.path,self.row) # never display an unverified cached overlay
                self.ready.emit(self.key,self.cached,'');return
            flags=(self.flags[0],self.flags[1] and self.opacity>0,self.flags[2]);arr=compact.render(self.path,self.row,self.geom,*flags)
            if 0<self.opacity<100 and self.flags[1]:
                import cv2
                # Blend only the heat layer, preserving ROI/box visibility by
                # composing the non-heat result as the second endpoint.
                plain=compact.render(self.path,self.row,self.geom,self.flags[0],False,self.flags[2]);arr=cv2.addWeighted(arr,self.opacity/100,plain,1-self.opacity/100,0)
            rgb=arr[:,:,::-1].copy();h,w=rgb.shape[:2];image=QImage(rgb.data,w,h,3*w,QImage.Format.Format_RGB888).copy()
            self.ready.emit(self.key,image,'')
        except Exception as exc:self.ready.emit(self.key,None,str(exc))
