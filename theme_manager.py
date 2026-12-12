"""Central presentation palette. Image canvas and defect geometry stay unchanged."""
import re
LIGHT={
'#202a35':'#eef2f6','#151a21':'#e3eaf0','#252b33':'#ffffff','#343c47':'#c9d4df','#dce1e8':'#243444','#e7edf5':'#23384b','#b9ddf5':'#315b83','#263b4d':'#dce8f3','#d5e4f0':'#243d54','#263341':'#e3ebf3','#111820':'#ffffff','#41576a':'#a9bbca','#385872':'#bfd6e9','#75b6e1':'#2866a0','#28333f':'#e0e8ef','#32618b':'#c2d9ec','#41505e':'#c1ceda','#a0aab8':'#526375','#303843':'#e3eaf1','#414b58':'#b7c6d3','#414c5a':'#cfdeeb','#68717d':'#677687','#315b83':'#2866a0','#487da6':'#2866a0','#4076a4':'#1d5488','#28313b':'#e0e6ed','#39424e':'#b8c7d4','#244b3d':'#dcefe4','#a7e6c9':'#216647','#542e35':'#f7e1e3','#ffd0d7':'#a12636','#32674f':'#c5e6d3','#743e46':'#efc8cd','#31536b':'#c5d9e9','#181d24':'#ffffff','#222932':'#edf2f7','#303844':'#d7e0e9','#c6d0db':'#344b60','#3b4653':'#bccbd8','#7098b6':'#6a96b8','#151b22':'#dce5ed','#568fae':'#347eaa','#29313a':'#f7f9fc','#475463':'#b6c5d2','#181c22':'#e3eaf0','#aab5c2':'#4b6174','#eef5fc':'#203c56','#9ed5ff':'#225f91','#a4c2d8':'#49667e','#91d3ac':'#22734d','#f0a09c':'#ac3040','#172129':'#f5f8fb','#e5bc76':'#89600b','#ef9399':'#ad3040','#93d3b4':'#22734d','#e5b56b':'#89600b','#ed858a':'#ad3040','#7ec6a7':'#22734d','#aabac8':'#526375','#ee969d':'#ad3040','#e1c07b':'#89600b','#9bc9e9':'#315b83','#899bad':'#526375','#86b9dc':'#245e8e','#8bd0af':'#22734d','#203d34':'#e1f0e7','#493b25':'#f6eedb','#ffe0a0':'#79520b','#502b35':'#f8e4e5','#9abbd2':'#49667e','#343b45':'#dce5ed','#a4aebb':'#526375','#c2cbd5':'#344b60','#ddd':'#243444'}
_mode='Dark'
def color(value):return LIGHT.get(value.lower(),value) if _mode=='Light' else value
def translate(text):return re.sub(r'#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b',lambda m:color(m.group()),text)
def local(widget,style):
    widget.setProperty('themeSource',style);widget.setStyleSheet(translate(style))
def apply(app,mode,size,base):
    global _mode
    from PySide6.QtGui import QColor,QPalette
    _mode='Light' if mode=='Light' else 'Dark'
    palette=QPalette()
    roles={'Window':'#202a35','WindowText':'#dce1e8','Base':'#181d24','AlternateBase':'#222932','Text':'#dce1e8','Button':'#303843','ButtonText':'#dce1e8','Highlight':'#385872','HighlightedText':'#dce1e8','ToolTipBase':'#29313a','ToolTipText':'#dce1e8','PlaceholderText':'#a0aab8'}
    for role,v in roles.items():palette.setColor(getattr(QPalette.ColorRole,role),QColor(color(v)))
    for role in ('Text','WindowText','ButtonText'):palette.setColor(QPalette.ColorGroup.Disabled,getattr(QPalette.ColorRole,role),QColor(color('#68717d')))
    app.setPalette(palette)
    style=translate(base.replace('font-size:12px',f'font-size:{size}px'))
    style+='\nQLabel {background:transparent;} QToolTip {background:'+color('#29313a')+';color:'+color('#dce1e8')+';border:1px solid '+color('#475463')+';} QMenuBar::item:selected {background:'+color('#385872')+';} QAbstractItemView {selection-color:'+color('#dce1e8')+';} QScrollBar:vertical {background:'+color('#151b22')+';width:12px;} QScrollBar::handle:vertical {background:'+color('#7098b6')+';min-height:20px;} QScrollBar:horizontal {background:'+color('#151b22')+';height:12px;} QScrollBar::handle:horizontal {background:'+color('#7098b6')+';min-width:20px;} QSlider::groove:horizontal {height:5px;background:'+color('#39424e')+';} QSlider::handle:horizontal {background:'+color('#568fae')+';width:14px;margin:-5px 0;border-radius:7px;}'
    if _mode=='Light':style+='\nQPushButton#primary:enabled {color:white;} QGraphicsView {background:#11151a;color:#dce1e8;}'
    app.setStyleSheet(style)
    for w in app.allWidgets():
        source=w.property('themeSource')
        if isinstance(source,str):w.setStyleSheet(translate(source))
        w.update()
