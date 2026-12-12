"""Small offline SVG illustrations; not actual inspection images."""
def svg_for(page,colors):
    bg,box,fg,blue,green,amber,red=colors
    start=f'<svg xmlns="http://www.w3.org/2000/svg" width="560" height="230" viewBox="0 0 560 230"><rect width="560" height="230" rx="8" fill="{box}"/>'
    def text(x,y,t,color=fg):return f'<text x="{x}" y="{y}" font-size="13" font-family="sans-serif" text-anchor="middle" fill="{color}">{t}</text>'
    def line(x,y,a,b,color=blue,dash=''):return f'<path d="M{x} {y} L{a} {b}" stroke="{color}" stroke-width="2" stroke-dasharray="{dash}" fill="none"/>'
    def rect(x,y,w,h,fill,stroke='none'):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}" stroke="{stroke}"/>'
    def dot(x,y,c,r=5):return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
    if page=='Computer Vision Pipeline':
        # Match locate._locate: side strips straddle fitted side edges,
        # end strips straddle visible end, corner squares center on intersections.
        body=''
        for x,orientation in ((84,'TOP'),(364,'BOTTOM')):
            span=112; right=x+span; margin=.055*span; corner=.13*span
            top,bottom=34,184
            end=64 if orientation=='TOP' else 154
            y0,y1=(end,bottom) if orientation=='TOP' else (top,end)
            body+=text(x+span/2,18,orientation+' / '+('1_1' if orientation=='TOP' else '2_1'),fg)
            body+=rect(x-38,top,span+76,bottom-top,bg)
            body+=f'<rect x="{x}" y="{y0}" width="{span}" height="{y1-y0}" fill="#b0b6ba"/>'
            def roi(rx,ry,rw,rh,color):
                return f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="1.5"/>'
            for edge in (x,right):
                body+=roi(edge-margin,y0,2*margin,y1-y0,blue)
            for aa,bb in ((.10,.30),(.70,.90)):
                body+=roi(x+aa*span,end-margin,(bb-aa)*span,2*margin,blue)
            for edge in (x,right):
                body+=roi(edge-corner,end-corner,2*corner,2*corner,amber)
            body+=text(x-24,(y0+y1)/2,'L',blue)+text(right+24,(y0+y1)/2,'R',blue)
            label_y=end-20 if orientation=='TOP' else end+25
            body+=text(x+.20*span,label_y,'EL',blue)+text(x+.80*span,label_y,'ER',blue)
            corner_y=end+27 if orientation=='TOP' else end-20
            body+=text(x-24,corner_y,'CL',amber)+text(right+24,corner_y,'CR',amber)
        body+=text(280,202,'L / R: Side edges    ·    EL / ER: End ROIs',blue)
        body+=text(280,220,'CL / CR: Corner ROIs    ·    Six ROI slots per view',amber)
    elif page=='ML Inference':
        body=text(280,19,'122 input slots')
        for x in (100,280,460):
            body+=line(280,25,x,44)+dot(x,50,blue,9)
            for dx in (-33,33):
                body+=line(x,58,x+dx,85)+dot(x+dx,91,blue,7)
                for dd in (-16,16):body+=line(x+dx,98,x+dx+dd,122)+rect(x+dx+dd-7,122,14,15,green if dd<0 else red)
            body+=text(x,156,'Tree '+str((x+80)//180))+line(x,161,280,180)
        body+=rect(165,180,230,32,bg,blue)+text(280,200,'Margin → sigmoid → score',blue)
    elif page=='DL Inference':
        body=rect(16,20,80,80,'#aeb4b9')+rect(16,20,22,80,'#434d55')+line(100,60,135,60)+text(56,117,'Patch')
        for d in (12,8,4,0):body+=rect(140+d,25-d,60,65,box,blue)
        body+=text(175,117,'ResNet18')+line(215,60,252,60)
        for i in range(6):body+=rect(260,30+i*10,70-i*4,6,green)
        body+=text(300,117,'384 features')+line(335,60,365,60)+f'<ellipse cx="420" cy="66" rx="48" ry="45" fill="none" stroke="{green}" stroke-dasharray="4 4"/>'
        for x,y in [(395,45),(415,35),(430,57),(440,77),(405,80),(420,92),(398,64)]:body+=dot(x,y,green)
        body+=dot(525,70,red,7)+line(440,77,525,70,amber,'4 4')+text(420,124,'Normal bank')+text(520,94,'New',red)+rect(80,154,400,46,bg,blue)+text(280,173,'Nearest normal distance per feature')+text(280,191,'Maximum across patches and ROI groups')
    elif page=='Score Calculation':
        body=''
        for x,title in [(12,'Edge deviation'),(194,'Dark blob'),(376,'Curvature')]:body+=rect(x,10,172,170,bg)+text(x+86,198,title)
        body+=rect(65,25,105,140,'#aeb4b9')+line(65,25,65,165,blue,'4 4')+f'<path d="M65 25 V65 L90 92 L65 117 V165" fill="none" stroke="{red}" stroke-width="3"/>'+line(65,92,90,92,amber)+rect(222,25,130,140,'#aeb4b9')+f'<ellipse cx="258" cy="93" rx="20" ry="32" fill="#343b41" stroke="{red}"/>'+line(387,92,538,92,blue,'4 4')+f'<path d="M387 92 L411 90 L429 57 L449 125 L470 52 L490 112 L510 89 L538 92" fill="none" stroke="{red}" stroke-width="3"/>'+text(280,219,'Illustrative measurements, not trained model attribution')
    else:return None
    return start+body+'</svg>'
