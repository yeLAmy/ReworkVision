"""Offline, read-only engineering diagrams. No model training or inference."""
import html,json,csv
import advanced,compact_inspection as compact
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QTextBrowser,QDoubleSpinBox,QSlider,QCheckBox,QFormLayout,QStackedWidget,QPushButton,QFileDialog,QInputDialog,QMessageBox,QListWidget
from PySide6.QtCore import Qt,QUrl,QByteArray
from PySide6.QtGui import QImage,QPainter,QTextDocument,QPalette
from PySide6.QtSvg import QSvgRenderer

PAGES=['System Architecture','Computer Vision Pipeline','Feature Engineering','ML Inference','DL Inference','Score Calculation','Decision Pipeline','Interactive Simulator','Actual Inspection Examples','Development Roadmap']
MODES={'Legacy ML':'legacy','Shadow':'shadow','Advanced ML Only':'advanced_only','Hybrid ML':'hybrid','Ensemble':'ensemble'}

from architecture_logic import simulate,geometry

class DiagramBrowser(QTextBrowser):
    def __init__(self):
        super().__init__();self.diagram=None
    def loadResource(self,kind,url):
        if url.scheme()=="rvdiagram" and self.diagram is not None:return self.diagram
        return super().loadResource(kind,url)

class Page(QWidget):
    def __init__(self,owner,lang):
        super().__init__();self.owner=owner;self.lang=lang
        self.cfg=advanced.settings({'phase2':getattr(owner,'phase_state',None) or {}})
        if not getattr(owner,'phase_state',None):self.cfg['mode']='legacy'
        self.lo=float(getattr(owner,'low',.2));self.hi=float(getattr(owner,'high',.8));self.doc=getattr(owner,'recipe_doc',None) or {}
        l=QVBoxLayout(self);head=QHBoxLayout();l.addLayout(head);self.nav=QListWidget();self.nav.addItems(PAGES);self.nav.setMinimumWidth(210);self.nav.setMaximumWidth(245);self.nav.setCurrentRow(0);head.addWidget(QLabel("SYSTEM ARCHITECTURE & INSPECTION PIPELINE"),1);self.load_example=QPushButton("Load Inspection Example…");head.addWidget(self.load_example);self.load_example.clicked.connect(self.read_example);self.example=None
        content=QHBoxLayout();l.addLayout(content,1);content.addWidget(self.nav);self.stack=QStackedWidget();content.addWidget(self.stack,1);self.browser=DiagramBrowser();self.browser.setOpenLinks(False);self.browser.anchorClicked.connect(self.link);self.stack.addWidget(self.browser)
        self.sim=QWidget();self.stack.addWidget(self.sim);sl=QVBoxLayout(self.sim);form=QFormLayout();sl.addLayout(form)
        self.mode=QComboBox();self.mode.addItems(list(MODES));self.mode.setCurrentText(next((k for k,v in MODES.items() if v==self.cfg['mode']),'Advanced ML Only'));form.addRow('Inspection Mode',self.mode)
        self.fields={}
        for key,label,initial,maxv,dec in [('legacy','Legacy ML score',.45,1,4),('ml','Advanced ML score',.94,1,4),('inward','Inward deviation',.0203,.1,5),('outward','Outward deviation',.02545,.1,5),('blob','Blob area',.00223,.1,5),('curve','Curvature',.00397,.1,5),('support','ROI support',1,1,4)]:
            w=QDoubleSpinBox();w.setDecimals(dec);w.setRange(0,maxv);w.setSingleStep(.01 if maxv==1 else .0001);w.setValue(initial);s=QSlider(Qt.Orientation.Horizontal);s.setRange(0,1000);s.setValue(round(initial/maxv*1000));row=QHBoxLayout();row.addWidget(s,1);row.addWidget(w);form.addRow(label,row);self.fields[key]=w
            s.valueChanged.connect(lambda v,w=w,m=maxv:w.setValue(v*m/1000));w.valueChanged.connect(lambda v,s=s,m=maxv:self.sync(s,round(v/m*1000)));w.valueChanged.connect(self.update_sim)
        self.quality=QCheckBox('Valid ROI / inspection quality');self.quality.setChecked(True);buttons=QHBoxLayout();buttons.addWidget(self.quality,1);reset=QPushButton('Reset Example');buttons.addWidget(reset);reset.clicked.connect(self.reset);sl.addLayout(buttons);self.out=QTextBrowser();sl.addWidget(self.out,1);self.mode.currentTextChanged.connect(self.update_sim);self.quality.toggled.connect(self.update_sim);self.nav.currentTextChanged.connect(self.render);lang.currentTextChanged.connect(self.render);self.render()
    def reset(self):
        for k,v in dict(legacy=.45,ml=.94,inward=.0203,outward=.02545,blob=.00223,curve=.00397,support=1).items():self.fields[k].setValue(v)
        self.quality.setChecked(True)
    def sync(self,w,v):
        old=w.blockSignals(True);w.setValue(v);w.blockSignals(old)
    def link(self,url):
        s=url.toString();prefix='rv:'
        if s.startswith(prefix):
            p=s[len(prefix):];i=int(p) if p.isdigit() else -1
            if 0<=i<len(PAGES):self.nav.setCurrentRow(i)
    def tr(self,en,ko):return ko if self.lang.currentText()=='한국어' else en
    def colors(self):
        dark=self.palette().color(QPalette.ColorRole.Window).lightness()<128
        return ('#19232e','#293c4d','#e3edf5','#b9ddf5','#91d3ac','#eac17b','#ef9696') if dark else ('#ffffff','#e9f1f7','#1c2935','#235477','#176b4f','#8a5a0a','#a72f35')
    def wrap(self,title,body):
        bg,box,fg,blue,green,amber,red=self.colors();return f'<html><body style="background:{bg};color:{fg};font-size:12pt"><h2 style="color:{blue}">{html.escape(title)}</h2>{body}</body></html>'
    def node(self,title,desc='',target=None,active=False):
        bg,box,fg,blue,green,amber,red=self.colors();t=html.escape(title);t=f'<a style="color:{green if active else blue}" href="rv:{PAGES.index(target)}"><b>{t}</b></a>' if target else f'<b style="color:{green if active else blue}">{t}</b>'
        return f'<table width="100%" cellspacing="0" cellpadding="9" style="background:{box};border:1px solid {green if active else blue}"><tr><td align="center">{t}<br>{html.escape(desc)}</td></tr></table>'
    def arrow(self):return '<p align="center" style="margin:0;font-size:17pt">↓</p>'
    def active(self):
        a,b=advanced.limits(self.cfg,self.cfg['model_type'],self.lo,self.hi);return self.node(str(self.doc.get('name','No saved recipe')),f"{self.cfg['mode']} / {self.cfg['model_type'].upper()} · Global {self.lo:.4f}/{self.hi:.4f} · Advanced {a:.4f}/{b:.4f}")
    def architecture(self):
        n=self.node;ar=self.arrow();c=self.cfg;kind=c['model_type'];mode=c['mode'];ml=n('Feature Engineering','Intensity · Edge · Blob · Curvature','Feature Engineering')+ar+n('122 advanced input slots','6 × 14 + 14 + 6 × 4','Feature Engineering')+ar
        ml+='<p align="center">Select ONE advanced model / 모델 중 하나 선택</p>'
        for name,k in [('Logistic Regression','lr'),('Random Forest','rf'),('XGBoost','xgb')]:ml+=n(name,'Selected advanced model' if kind==k else 'Alternative model','ML Inference',kind==k and mode not in ('legacy','shadow'))
        ml+=ar+n('Advanced ML NG Score','0–1; not necessarily calibrated probability','ML Inference')+n('Legacy ML','24 intensity slots · Logistic Regression','ML Inference',mode in ('legacy','shadow'))
        dl=n('ROI Patch Extraction','Default tile 256 · overlap 64','DL Inference')+ar+n('ResNet18 CNN','Pretrained · layer2 + layer3','DL Inference')+ar+n('384-dimensional features','L2 normalization','DL Inference')+ar+n('PatchCore','TOP / BOTTOM × ROI banks','DL Inference')+ar+n('Anomaly Score','Maximum nearest distance · independent experiment','DL Inference')+n('EfficientAD','Future alternative, not a sequential stage','Development Roadmap')
        return self.active()+'<p>'+self.tr('Click diagram titles for technical details.','다이어그램 제목을 클릭하면 상세 설명으로 이동합니다.')+'</p>'+ar+n('INPUT IMAGE','Mono separator · TOP / BOTTOM')+ar+n('STAGE 01 — COMPUTER VISION','Grayscale · boundary localization · 6 ROI slots · quality checks','Computer Vision Pipeline')+ar+f'<table width="100%" cellspacing="7"><tr><td width="50%" valign="top"><h3>02-A · MACHINE LEARNING</h3>{ml}</td><td width="50%" valign="top"><h3>02-B · DEEP LEARNING</h3>{dl}</td></tr></table>'+n('STAGE 03 — ACTIVE ML DECISION ENGINE','ML path only · DL does not change this decision','Decision Pipeline',True)+ar+n('FINAL SCORE & CATEGORY','Mode-specific thresholds and quality gate','Interactive Simulator')+(self.bands(*(advanced.limits(c,kind,self.lo,self.hi) if mode=='advanced_only' else (self.lo,self.hi))) if mode in ('advanced_only','legacy','shadow') else '<p>Hybrid / Ensemble: category follows mode-specific rules; no single score band.</p>')+n('FUTURE ML + DL FUSION','Not implemented / not validated','Development Roadmap')
    def bands(self,lo,hi):
        _,_,_,_,g,a,r=self.colors();return f'<table width="100%" cellspacing="0" cellpadding="0"><tr><td width="{max(.1,lo*100):.2f}%" bgcolor="{g}">&nbsp;</td><td width="{(hi-lo)*100:.2f}%" bgcolor="{a}">&nbsp;</td><td width="{max(.1,(1-hi)*100):.2f}%" bgcolor="{r}">&nbsp;</td></tr></table><table width="100%" cellpadding="6"><tr><td style="color:{g}"><b>OK Candidate</b><br>&lt; {lo:.4f}</td><td style="color:{a}"><b>Need Review</b><br>{lo:.4f} ≤ score &lt; {hi:.4f}</td><td style="color:{r}"><b>High NG</b><br>≥ {hi:.4f}</td></tr></table>'
    def render(self,*_):
        page=self.nav.currentItem().text();self.load_example.setVisible(page==PAGES[8]);self.stack.setCurrentIndex(int(page=='Interactive Simulator'))
        if page=='Interactive Simulator':self.update_sim();return
        n=self.node;ar=self.arrow();tr=self.tr
        if page==PAGES[0]:body=self.architecture()
        elif page==PAGES[1]:body=self.diagram_tag()+n('Grayscale image')+ar+n('Separator boundary localization')+ar+n('Six ROI slots','left · right · end_left · end_right · corner_left · corner_right')+ar+n('Intensity / signed gradient / local blackhat / second difference')+f'<p>{tr("ROI reliability is checked before acceptance. Strong dark regions can be lighting or debris, not necessarily damage.","ROI 검출 신뢰도를 검사한다. 어두운 영역은 조명이나 이물일 수도 있으므로 손상을 확정하지 않는다.")}</p>'+n('See feature measurements','','Feature Engineering')
        elif page==PAGES[2]:body=n('84 local features','6 ROI × 14 measurements')+n('14 global summaries','Maximum across groups; support uses minimum')+n('24 intensity features','6 ROI × p99, p999, mean, ratio')+n('122 fixed input slots','Disabled features are zeroed; not 122 active measurements in every recipe')+'<p>'+tr('Edge: inward, outward, length, area, count. Blob: area, contrast, length, width, count. Curvature: curvature, count, roughness. Support: valid gradient fraction.','경계: 안/밖 편차, 길이, 면적, 횟수. Blob: 면적, 대비, 길이, 폭, 횟수. 곡률: 곡률, 횟수, 거칠기. Support: 유효 경계 검출 비율.')+'</p>'+n('Geometry equations','','Score Calculation')
        elif page==PAGES[3]:body=self.diagram_tag()+n('Input feature vector')+ar+'<table width="100%" cellpadding="8"><tr><td>'+n('Tree 1','leaf contribution')+'</td><td>'+n('Tree 2','leaf contribution')+'</td><td>'+n('Tree K','leaf contribution')+'</td></tr></table>'+ar+n('XGBoost margin','z = bias + Σ tree contributions')+ar+n('Sigmoid','p = 1 / (1 + exp(−z))')+'<p>LR: sigmoid(b + Σ wᵢxᵢ), standardized features in advanced LR.<br>RF: mean of tree leaf NG scores.<br>XGBoost: native booster prediction; optional logit calibration.</p><p>'+tr('High NG score means the learned feature combination resembles NG training examples, not defect severity or proof of a specific cause.','NG 점수가 높다는 것은 학습된 특징 조합이 불량에 가깝다는 뜻이지 손상 정도나 특정 원인을 확정하는 것은 아니다.')+'</p>'
        elif page==PAGES[4]:body=self.diagram_tag()+n('Native ROI patches','Pad, grayscale repeated to 3 channels, ImageNet normalization')+ar+n('Pretrained ResNet18','Layer2: 128 channels · Layer3: 256 channels')+ar+n('Local pooling + alignment + concatenate','384 channels · L2 normalize · mask valid locations')+ar+n('Compare with normal memory bank','Separate orientation and ROI group')+ar+n('d(f) = min ||f − m||₂','Exact nearest neighbor · bounded block search')+ar+n('Image anomaly = max d(f)','Maximum across valid features and ROI groups · range about 0–2')+'<p>Training: normal only → bounded priority reservoir → projected greedy k-center → bank. Validation freezes separate DL thresholds; no ML threshold reuse. EfficientAD is a future teacher/student alternative.</p>'
        elif page==PAGES[5]:body=self.diagram_tag()+n('r(x) = clip((x − 0.5) / 0.5, 0, 1)')+n('Edge','r(max(inward, 0.65 × outward) / edge_limit)')+n('Blob','r(blob_area / blob_limit)')+n('Curvature','r(curvature / curvature_limit)')+n('Geometry Rule','max(enabled tool scores)')+f'<p>Current limits: {self.cfg["edge_limit"]:.4f} / {self.cfg["blob_limit"]:.4f} / {self.cfg["curvature_limit"]:.4f}. Support minimum: {self.cfg["min_support"]:.2f}.</p><p>{tr("Geometry scores are not summed into XGBoost. The trained model consumes measurements, not these three rule scores as a weighted sum.","Geometry 점수의 합이 XGBoost 점수는 아니다. 학습 모델은 측정 특징을 입력으로 사용한다.")}</p>'+n('Try live calculations','','Interactive Simulator')
        elif page==PAGES[6]:body=self.active()+''.join(n(k,desc) for k,desc in [('Legacy / Shadow','Legacy score with global thresholds; advanced output is reference in Shadow.'),('Advanced Only','Selected advanced score with custom model thresholds or global fallback; invalid support → Review.'),('Hybrid','Preserve legacy High NG; quality gate; rule_high or advanced high → High; global low rule or advanced low or legacy Review → Review.'),('Ensemble','Most conservative category of legacy and advanced; display maximum score when valid.'),('PatchCore','Independent evaluation; separate frozen thresholds.')])+n('Interactive Simulator','','Interactive Simulator')+'<p>Hybrid and Ensemble displayed max score is not itself a universal category threshold.</p>'
        elif page==PAGES[8]:body=n('Read-only example','Example: inspect false positives')+n('TEST_NG aggregate','Review false negatives')+'<p>High NG on a ground-truth OK image is an overkill example. A score alone cannot identify a causal feature. No source images or company identifiers are embedded. Feature attribution requires separate analysis.</p>'
        else:body=n('Current','Computer Vision + ML; XGBoost active baseline',active=True)+n('Experimental','Standalone PatchCore training / evaluation / inference')+n('Next','2.14 anomaly heatmap · 2.15 EfficientAD · 2.16 live shadow and fusion')+n('Later','2.17 reliability · 3.0 production qualification')
        if page==PAGES[8] and self.example:body=self.example_html()+body
        self.install_diagram(page);self.browser.setHtml(self.wrap(page,body))
    def diagram_tag(self):return '<p align="center"><img src="rvdiagram:current" width="560" height="230"></p>'
    def install_diagram(self,page):
        from architecture_diagrams import svg_for
        raw=svg_for(page,self.colors())
        self.browser.diagram=None
        if not raw:return
        r=QSvgRenderer(QByteArray(raw.encode('utf-8')));img=QImage(1120,460,QImage.Format.Format_ARGB32);img.fill(Qt.GlobalColor.transparent);p=QPainter(img);r.render(p);p.end();self.browser.diagram=img
    def read_example(self):
        path,_=QFileDialog.getOpenFileName(self,'Open local inspection results','','CSV (*.csv)')
        if not path:return
        try:
            # Stream one local CSV, retaining only the selected row.
            with open(path,encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                if not {'cell_id','final_score','category','advanced_details'}<=set(reader.fieldnames or []):raise ValueError('Select detailed results.csv, not export manifest.')
                if not reader.fieldnames:raise ValueError('Empty CSV')
            choice,ok=QInputDialog.getText(self,'Inspection example','Enter Cell ID (first matching row) or 1-based row number:')
            if not ok or not choice.strip():return
            choice=choice.strip();index=int(choice)-1 if choice.isdecimal() else None
            with open(path,encoding='utf-8-sig',newline='') as f:
                r=next((r for i,r in enumerate(csv.DictReader(f)) if (i==index if index is not None else r.get('cell_id','').casefold()==choice.casefold())),None)
            if r is None:raise ValueError('No matching row')
            self.example=r;self.render()
        except Exception as e:QMessageBox.warning(self,'Cannot open example',str(e))
    def example_html(self):
        r=self.example
        try:d=json.loads(r.get('advanced_details') or '{}')
        except ValueError:d={}
        if not isinstance(d,dict):d={}
        fields=[('Cell / view',str(r.get('cell_id',''))+' / '+str(r.get('orientation',''))),('Recorded decision mode',r.get('decision_mode','')),('Legacy ML score',r.get('model_score','')),('Advanced model score',d.get('ml_score','')),('Final Score',r.get('final_score','')),('Category',r.get('category','')),('Recorded reason',r.get('classification_reason',''))]
        c=d.get('settings');
        if isinstance(c,dict):
            try:
                lo,hi=advanced.limits(c,d.get('ml_type'),float(r['ok_threshold']),float(r['high_ng_threshold']));fields.append(('Recorded advanced thresholds',f'{lo:.4f} / {hi:.4f}'))
            except (ValueError,KeyError,TypeError):pass
        tools=d.get('tools');fields.extend((f'Geometry {k}',str(v)) for k,v in (tools.items() if isinstance(tools,dict) else []) if isinstance(v,(float,int)))
        return self.node('Imported inspection example','Recorded values only; no inference or feature attribution')+''.join(self.node(k,str(v)) for k,v in fields)+'<p>Ground truth is not inferred from filename. Imported results are not modified.</p>'
    def update_sim(self,*_):
        v={k:w.value() for k,w in self.fields.items()};mode=MODES[self.mode.currentText()];scores,rule=geometry(self.cfg,v['inward'],v['outward'],v['blob'],v['curve']);r=simulate(mode,self.cfg,self.lo,self.hi,v['legacy'],v['ml'],rule,self.quality.isChecked(),v['support']);a,b=advanced.limits(self.cfg,self.cfg['model_type'],self.lo,self.hi);s=r['final_score'];s='Unavailable' if s=='' else f'{s:.6f}';body=self.active()+self.node('Geometry rule',f"Edge {scores['edge']:.4f} · Blob {scores['blob']:.4f} · Curvature {scores['curvature']:.4f} · max enabled {rule:.4f}")+self.node('Selected path',f'{mode} · Legacy {v["legacy"]:.4f} · Advanced {v["ml"]:.4f}')+self.arrow()+self.node('Final Score: '+s,r['category'],active=True)+f'<p>{html.escape(r["classification_reason"])}</p><p>Global {self.lo:.4f}/{self.hi:.4f} · Advanced {a:.4f}/{b:.4f} · rule high {self.cfg["rule_high"]:.4f}</p><p>Educational inputs only. Calls existing classification functions; does not run a trained model or change settings.</p>';self.out.setHtml(self.wrap('INTERACTIVE DECISION PIPELINE',body+(self.bands(*( (a,b) if mode=='advanced_only' else (self.lo,self.hi))) if mode in ('advanced_only','legacy','shadow') else '<p>Hybrid / Ensemble: no single threshold band.</p>')))
