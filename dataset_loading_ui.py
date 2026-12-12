"""Modal status dialog; the scan runs off the Qt GUI thread."""
from language_ui import tr
import threading,time,queue
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QProgressBar,QPushButton
from dataset_loading import prepare

class LoadingDialog(QDialog):
    def __init__(self,parent,folder,commit,cancelable=True):
        super().__init__(parent);self.setWindowTitle('Loading Image Dataset');self.resize(560,220)
        self.folder=folder;self.commit=commit;self.cancelable=cancelable;self.stop=threading.Event();self.events=queue.Queue();self.started=time.monotonic();self._completed=False;self.error=None;self.committed=False;self.finishing=False
        l=QVBoxLayout(self);heading=QLabel('LOADING IMAGE DATASET');heading.setObjectName('panelHeading');l.addWidget(heading)
        path=QLabel(f"{len(folder.get('folders',[]))} folders · {len(folder.get('files',[]))} individual files" if isinstance(folder,dict) else str(folder));path.setWordWrap(True);l.addWidget(path);self.stage=QLabel('Discovering image files…');l.addWidget(self.stage)
        self.bar=QProgressBar();self.bar.setRange(0,0);l.addWidget(self.bar);self.count=QLabel('Files found: 0');l.addWidget(self.count);self.elapsed=QLabel('Elapsed: 00:00');l.addWidget(self.elapsed)
        self.cancel=QPushButton(tr('Cancel'));self.cancel.setEnabled(cancelable);self.cancel.clicked.connect(self.reject);l.addWidget(self.cancel)
        self.timer=QTimer(self);self.timer.timeout.connect(self.poll);self.timer.start(100)
        QTimer.singleShot(0,self.start)
    def start(self):
        def work():
            try:
                from source_manager361 import prepare_sources
                fn=prepare_sources if isinstance(self.folder,dict) else prepare
                r=fn(self.folder,lambda *p:self.events.put(('progress',p)),self.stop.is_set);self.events.put(('result',r))
            except InterruptedError:self.events.put(('cancel',None))
            except Exception as exc:self.events.put(('error',str(exc)))
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start()
    def poll(self):
        sec=int(time.monotonic()-self.started);self.elapsed.setText(f'Elapsed: {sec//60:02d}:{sec%60:02d}')
        while True:
            try:kind,value=self.events.get_nowait()
            except queue.Empty:return
            if kind=='progress':
                if self.stop.is_set():continue
                stage,n,total=value;self.stage.setText(stage+'…');self.bar.setRange(0,total if total else 0);self.bar.setValue(n);self.count.setText(f'Files processed: {n:,} / {total:,}' if total else f'Files found: {n:,}')
            elif kind=='result' and not self.stop.is_set():
                self.finishing=True;self.cancel.setEnabled(False);self.stage.setText('Finalizing inspection workspace…');self.bar.setRange(0,0);self.count.setText(f'{len(value[0]):,} images ready');QTimer.singleShot(30,lambda data=value:self.finish(data));return
            else:
                if kind=='error':self.error=value
                self.end_commit(value if kind=='error' else None, cancelled=True);return
    def finish(self,data):
        if self._completed:return
        try:self.steps=iter(self.commit(data));self.next_step()
        except Exception as exc:self.end_commit(exc)
    def next_step(self):
        if self._completed:return
        try:
            stage,n,total=next(self.steps)
            self.stage.setText(stage+'…');self.bar.setRange(0,total if total else 0);self.bar.setValue(n);self.count.setText(f'Rows processed: {n:,} / {total:,}' if total else 'Preparing workspace')
            QTimer.singleShot(1,self.next_step)
        except StopIteration:self.end_commit()
        except Exception as exc:self.end_commit(exc)
    def end_commit(self,error=None,cancelled=False):
        self.error=str(error) if error is not None else None;self.committed=error is None and not cancelled;self._completed=True;self.timer.stop()
        QDialog.done(self,int(QDialog.DialogCode.Accepted if self.committed else QDialog.DialogCode.Rejected))
    def reject(self):
        if self._completed:super().reject();return
        if self.cancelable and not self.finishing:self.stop.set();self.cancel.setEnabled(False);self.stage.setText('Cancelling safely…')
    def closeEvent(self,event):
        if self._completed:event.accept()
        else:self.reject();event.ignore()
