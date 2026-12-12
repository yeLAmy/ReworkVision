"""Searchable offline English/Korean engineering guide and numerical sandbox."""
from language_ui import tr
import math,html
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QLineEdit,QTreeWidget,QTreeWidgetItem,QTextBrowser,QComboBox,QPushButton,QTabWidget,QWidget,QFormLayout,QDoubleSpinBox,QSpinBox)
from PySide6.QtCore import Qt,QSettings
from knowledge_content import TOPICS
from architecture_ui import Page
class Dialog(QDialog):
    def __init__(self,parent,initial=None):
        super().__init__(parent);self.setWindowTitle(tr('Engineering Knowledge Center'));self.resize(1050,760);self.settings=QSettings('ReworkVision','Knowledge');l=QVBoxLayout(self);self.tabs=QTabWidget();l.addWidget(self.tabs)
        page=QWidget();self.tabs.addTab(page,'Reference / 기술 문서');pl=QVBoxLayout(page);r=QHBoxLayout();pl.addLayout(r);self.search=QLineEdit();self.search.setPlaceholderText('Search / 검색');r.addWidget(self.search,1);self.lang=QComboBox();self.lang.addItems(['English','한국어']);self.lang.setCurrentText(self.settings.value('language','English'));r.addWidget(self.lang);h=QHBoxLayout();pl.addLayout(h,1);self.tree=QTreeWidget();self.tree.setHeaderHidden(True);self.tree.setMinimumWidth(220);h.addWidget(self.tree,1);self.browser=QTextBrowser();self.browser.setOpenExternalLinks(True);h.addWidget(self.browser,3);self.tree.currentItemChanged.connect(self.show_topic);self.search.textChanged.connect(self.populate);self.lang.currentTextChanged.connect(self.language);self.populate();
        if initial:
            for i in range(self.tree.topLevelItemCount()):
                g=self.tree.topLevelItem(i)
                for j in range(g.childCount()):
                    item=g.child(j)
                    if initial.lower() in item.text(0).lower():self.tree.setCurrentItem(item);break
        self.architecture=Page(parent,self.lang);self.tabs.addTab(self.architecture,"Rework Vision Internals / 검사 원리")
        calc=QWidget();self.tabs.addTab(calc,'Calculation Lab / 계산 실습');cl=QVBoxLayout(calc);self.kind=QComboBox();self.kind.addItems(['XGBoost margin','Logistic Regression','Random Forest','PatchCore distance','CNN convolution','Coreset memory','EfficientAD discrepancy','Zero-miss confidence bound','Inspection metrics','Percentile simulator','Hybrid throughput']);cl.addWidget(self.kind);self.info=QLabel('Illustrative examples only / 실제 모델 추론이 아닌 계산 예제');self.info.setWordWrap(True);cl.addWidget(self.info);self.form=QFormLayout();cl.addLayout(self.form);self.calc_out=QTextBrowser();cl.addWidget(self.calc_out,1);self.kind.currentTextChanged.connect(self.build_calc);self.build_calc();b=QPushButton(tr('Close'));b.clicked.connect(self.reject);l.addWidget(b)
    def language(self,s):self.settings.setValue('language',s);self.show_topic(self.tree.currentItem(),None)
    def populate(self,*_):
        q=self.search.text().casefold().strip();self.tree.clear();groups={};first=None
        for i,(section,title,en,ko,url) in enumerate(TOPICS):
            if q and q not in (' '.join((section,title,en,ko))).casefold():continue
            if section not in groups:groups[section]=QTreeWidgetItem(self.tree,[section]);groups[section].setFlags(groups[section].flags()&~Qt.ItemFlag.ItemIsSelectable)
            item=QTreeWidgetItem(groups[section],[title]);item.setData(0,Qt.ItemDataRole.UserRole,i);first=first or item
        self.tree.expandAll()
        if first:self.tree.setCurrentItem(first)
        else:self.browser.setPlainText('No matching topic / 검색 결과 없음')
    def show_topic(self,item,old=None):
        if not item:return
        i=item.data(0,Qt.ItemDataRole.UserRole)
        if i is None:return
        group,title,en,ko,url=TOPICS[i];body=en if self.lang.currentText()=='English' else ko;ref=f'<p><a href="{html.escape(url)}">Official reference / 공식 출처 (opens browser)</a></p>' if url else '';self.browser.setHtml(f'<h1>{title}</h1><p><i>Rework Vision reference · {group}</i></p>{body}{ref}')
    def build_calc(self,*_):
        while self.form.rowCount():self.form.removeRow(0)
        self.values=[];k=self.kind.currentText()
        specs={ 'XGBoost margin':[('Bias',0,-10,10),('Tree 1',.8,-10,10),('Tree 2',.5,-10,10),('Tree 3',.3,-10,10)],'Logistic Regression':[('Bias',-.5,-10,10),('Feature x1',1,-10,10),('Weight w1',.8,-10,10),('Feature x2',2,-10,10),('Weight w2',.3,-10,10)],'Random Forest':[('Tree 1 NG',.2,0,1),('Tree 2 NG',.7,0,1),('Tree 3 NG',.9,0,1)],'PatchCore distance':[('Feature x',6,0,8),('Feature y',5,0,8)],'CNN convolution':[('Pixel 1',1,-10,10),('Pixel 2',2,-10,10),('Pixel 3',3,-10,10),('Kernel 1',-1,-10,10),('Kernel 2',0,-10,10),('Kernel 3',1,-10,10)],'Coreset memory':[('Groups',12,1,12),('Candidates/group',2048,128,8192),('Ratio %',10,1,100),('Bank cap/group',512,16,2048),('Feature dimensions (L1=64, L1+L2=192, L2+L3=384)',384,1,1024)],'EfficientAD discrepancy':[('Teacher 1',.8,-10,10),('Student 1',.2,-10,10),('Teacher 2',.5,-10,10),('Student 2',.4,-10,10)],'Zero-miss confidence bound':[('Independent NG count',36,1,100000)],'Percentile simulator':[('Anomalous features',3,1,20),('Anomaly strength',.95,.5,2)],'Hybrid throughput':[('Daily images',20000,1,1000000),('DL routing %',10,0,100),('DL images/sec',.264,.001,100),('ML images/sec',2,.001,100)],'Inspection metrics':[('OK accepted',2508,0,100000),('OK review',134,0,100000),('OK high',8,0,100000),('NG accepted',0,0,100000),('NG review',8,0,100000),('NG high',28,0,100000)]}[k]
        for label,v,a,b in specs:
            integer=k in ('Coreset memory','Zero-miss confidence bound','Inspection metrics')
            w=QSpinBox() if integer else QDoubleSpinBox();w.setRange(a,b);w.setValue(v)
            if not integer:w.setDecimals(3);w.setSingleStep(.1)
            self.form.addRow(label,w);self.values.append(w);w.valueChanged.connect(self.calculate)
        self.calculate()
    def calculate(self,*_):
        k=self.kind.currentText();v=[w.value() for w in self.values];sig=lambda z:1/(1+math.exp(-z));pct=lambda a,b:f'{100*a/b:.2f}%' if b else 'N/A'
        if k=='XGBoost margin':z=sum(v);p=sig(z);s=f'z = {z:.4f}<br>sigmoid(z) = <b>{p:.6f}</b><br>Example baseline bands: '+('OK Candidate' if p<.18 else 'Need Review' if p<.9 else 'High NG Candidate')
        elif k=='Logistic Regression':z=v[0]+v[1]*v[2]+v[3]*v[4];s=f'z = b + x1·w1 + x2·w2 = {z:.4f}<br>p = <b>{sig(z):.6f}</b>'
        elif k=='Random Forest':s=f'Mean tree NG score = <b>{sum(v)/len(v):.6f}</b>'
        elif k=='PatchCore distance':bank=[(2,2),(2,3),(3,2),(3,3),(4,3),(3,4)];b=min(bank,key=lambda p:math.hypot(v[0]-p[0],v[1]-p[1]));s=f'Illustrative bank: {bank}<br>Nearest: {b}<br>√(({v[0]}−{b[0]})²+({v[1]}−{b[1]})²) = <b>{math.hypot(v[0]-b[0],v[1]-b[1]):.6f}</b><br>Unnormalized 2D example, not production distance.'
        elif k=='CNN convolution':s=f'Dot product (1D simplified filter, bias 0) = <b>{sum(a*b for a,b in zip(v[:3],v[3:])):.6f}</b>'
        elif k=='Coreset memory':g,c,r,cap,dim=v;n=min(c,cap,math.ceil(c*r/100));s=f'Vectors/group: {n}<br>Total vectors: {g*n:,}<br>Bank arrays: {g*n*dim*4/2**20:.3f} MiB<br>Excludes candidate pool, network and runtime.'
        elif k=='EfficientAD discrepancy':s=f'Simplified feature MSE = <b>{((v[0]-v[1])**2+(v[2]-v[3])**2)/2:.6f}</b><br>Illustrative scalar example; the actual ROI EfficientAD experimental detector uses spatial maps and calibrated statistics.'
        elif k=='Percentile simulator':
            import numpy as np
            n=int(v[0]);a=np.array([.25+.15*i/99 for i in range(100-n)]+[v[1]]*n);s=f'MAX: {a.max():.4f}<br>P99: {np.quantile(a,.99):.4f}<br>P95: {np.quantile(a,.95):.4f}<br>Mean: {a.mean():.4f}<br>Top 5% mean: {np.sort(a)[-5:].mean():.4f}'
        elif k=='Hybrid throughput':
            n,r,d,m=v;s=f'DL routed: {n*r/100:,.0f}<br>ML time: {n/m/3600:.2f} h<br>DL time: {n*r/100/d/3600:.2f} h<br>Sequential total: {(n/m+n*r/100/d)/3600:.2f} h (excludes I/O)'
        elif k=='Zero-miss confidence bound':s=f'One-sided 95% upper bound = 1−0.05^(1/{v[0]}) = <b>{100*(-math.expm1(math.log(.05)/v[0])):.4f}%</b><br>Assumes representative independent NG observations.'
        else:oa,orr,oh,na,nr,nh=v;ok=oa+orr+oh;ng=na+nr+nh;s=f'NG capture: {pct(nr+nh,ng)}<br>Underkill: {pct(na,ng)}<br>OK acceptance: {pct(oa,ok)}<br>High NG overkill: {pct(oh,ok)}<br>Manual review: {pct(orr+oh+nr+nh,ok+ng)}<br>High NG precision: {pct(nh,nh+oh)}'
        self.calc_out.setHtml(f'<h2>{k}</h2><p>{s}</p><p><i>Learning example / 학습용 예제. Real model settings and scores are separate.</i></p>')
