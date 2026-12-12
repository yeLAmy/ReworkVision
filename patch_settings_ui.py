from language_ui import tr
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QSpinBox,QCheckBox,QDialogButtonBox,QGridLayout,QPushButton
from patch_settings import PatchSettings
import roi_config

class SettingsDialog(QDialog):
    def __init__(self,parent,groups,current):
        super().__init__(parent);self.setWindowTitle('Advanced Patch Settings');self.result_settings=None;self.current=current;self.groups=tuple(groups)
        l=QVBoxLayout(self);l.addWidget(QLabel('Preview only — does not change the ML recipe.'))
        self.orientation=QComboBox();self.orientation.addItems(['filename','auto','top','bottom']);self.orientation.setCurrentText(current.orientation);l.addWidget(QLabel(tr('Orientation')));l.addWidget(self.orientation)
        self.fill=QSpinBox();self.fill.setRange(0,100);self.fill.setSuffix('%');self.fill.setValue(current.min_fill);l.addWidget(QLabel('Minimum ROI pixels per patch (0 = retain all nonempty patches)'));l.addWidget(self.fill)
        grid=QGridLayout();self.rows={};l.addLayout(grid)
        for j,label in enumerate(('ROI group','Include','Custom size','Tile (px)','Overlap (px)')):grid.addWidget(QLabel(label),0,j)
        for i,g in enumerate(groups,1):
            include=QCheckBox();include.setChecked(g in current.groups);custom=QCheckBox();custom.setChecked(any(a==g for a,_,_ in current.overrides));t=QSpinBox();t.setRange(64,1024);o=QSpinBox();o.setRange(0,1023);a,b=current.dimensions(g);t.setValue(a);o.setMaximum(a-1);o.setValue(b);t.valueChanged.connect(lambda n,w=o:w.setMaximum(n-1));custom.toggled.connect(t.setEnabled);custom.toggled.connect(o.setEnabled);t.setEnabled(custom.isChecked());o.setEnabled(custom.isChecked());self.rows[g]=(include,custom,t,o)
            grid.addWidget(QLabel(roi_config.LABELS[roi_config.NAMES.index(g)]),i,0)
            for j,w in enumerate(self.rows[g],1):grid.addWidget(w,i,j)
        self.error=QLabel('');self.error.setWordWrap(True);l.addWidget(self.error)
        reset=QPushButton('Reset advanced settings');reset.clicked.connect(self.reset);l.addWidget(reset)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);buttons.accepted.connect(self.apply);buttons.rejected.connect(self.reject);l.addWidget(buttons)
    def reset(self):
        self.orientation.setCurrentText('filename');self.fill.setValue(0)
        for inc,c,t,o in self.rows.values():inc.setChecked(True);c.setChecked(False);t.setValue(self.current.tile);o.setValue(self.current.overlap)
    def apply(self):
        try:
            groups=tuple(g for g,(i,c,t,o) in self.rows.items() if i.isChecked());overrides=tuple((g,t.value(),o.value()) for g,(i,c,t,o) in self.rows.items() if i.isChecked() and c.isChecked())
            self.result_settings=PatchSettings(groups,self.current.tile,self.current.overlap,overrides,self.fill.value(),self.orientation.currentText());self.accept()
        except ValueError as e:self.error.setText(str(e))
