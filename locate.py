import argparse, csv, re, json
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

MODES = ('filename', 'auto', 'top', 'bottom')
FIELDS = [
    'filename', 'cell_id', 'captured_at', 'date', 'time', 'code1', 'code2', 'tag',
    'view_code', 'filename_orientation', 'original_status', 'mode', 'orientation',
    'end_y_px', 'roi_method', 'roi_attempts', 'status', 'overlay', 'heatmap', 'warning', 'error',
    'suspect_count', 'max_suspect_score', 'top_suspects', 'model_score', 'model_version', 'score_details'
]


def image_files(folder):
    return sorted(
        f for f in Path(folder).iterdir()
        if f.is_file() and f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp') and not f.name.lower().endswith(('.roi.png','.heatmap.png'))
    )


def parse_filename(path):
    stem = re.sub(r'\(\d+\)$', '', Path(path).stem)
    m = re.fullmatch(r'MONO-SEPA_(\d{17})_([^_]+)_([^_]+)_([^_]+)_([^_]+)_([12]_1)_(.+)', stem, re.I)
    if not m:
        raise ValueError('unrecognized filename format')
    stamp, code1, code2, cell, tag, view, status = m.groups()
    dt = datetime.strptime(stamp, '%Y%m%d%H%M%S%f')
    return dict(
        cell_id=cell,
        captured_at=dt.isoformat(sep=' ', timespec='milliseconds'),
        date=dt.date().isoformat(),
        time=dt.time().isoformat(timespec='milliseconds'),
        code1=code1,
        code2=code2,
        tag=tag,
        view_code=view,
        filename_orientation={'1_1': 'TOP', '2_1': 'BOTTOM'}[view],
        original_status=status,
    )


def robust_norm(a):
    a = a.astype(np.float32)
    valid = np.isfinite(a)
    if not valid.any():
        return np.zeros_like(a, dtype=np.float32)
    vals = a[valid]
    lo = float(np.percentile(vals, 60))
    hi = float(np.percentile(vals, 99.5))
    if hi <= lo + 1e-6:
        return np.zeros_like(a, dtype=np.float32)
    out = (a - lo) / (hi - lo)
    return np.clip(out, 0, 1)


def mask_from_poly(shape, poly):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 255)
    return m


def contour_center(cnt):
    m = cv2.moments(cnt)
    if m['m00'] == 0:
        x, y, w, h = cv2.boundingRect(cnt)
        return x + w // 2, y + h // 2
    return int(m['m10'] / m['m00']), int(m['m01'] / m['m00'])


def _locate(gray, forced_orientation=None, relaxed=False):
    h, w = gray.shape
    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    ys = np.arange(int(.25 * h), int(.80 * h))

    def side(a, b, sign):
        lo, hi = int(a * w), int(b * w)
        profile = np.median(sign * dx[ys, lo:hi], axis=0)
        x = lo + int(np.argmax(profile))
        if profile.max() < (6 if relaxed else 12):
            raise ValueError('weak side edge')
        return x

    l, r = side(.20, .30, 1), side(.70, .80, -1)
    if not (.39 if relaxed else .43) * w < r - l < (.59 if relaxed else .55) * w:
        raise ValueError('unexpected cell width')

    span = r - l
    cols = np.r_[np.arange(l + int(.12 * span), l + int(.28 * span)), np.arange(l + int(.72 * span), l + int(.88 * span))]
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    p = np.median(dy[:, cols], axis=1)
    a, b = int(.10 * h), int(.23 * h)
    top = a + int(np.argmax(p[a:b]))
    a, b = int(.76 * h), int(.90 * h)
    bottom = a + int(np.argmax(-p[a:b]))
    tscore, bscore = float(p[top]), float(-p[bottom])
    auto = 'TOP' if tscore > bscore else 'BOTTOM'
    confident = max(tscore, bscore) >= 35 and min(tscore, bscore) <= .65 * max(tscore, bscore)
    orientation = forced_orientation or auto
    if not forced_orientation and not confident:
        raise ValueError('ambiguous visible end')
    if (tscore if orientation == 'TOP' else bscore) < (20 if relaxed else 35):
        raise ValueError('weak selected end; check orientation')
    if confident and orientation != auto:
        raise ValueError('selected orientation conflicts with image; check orientation')
    end = top if orientation == 'TOP' else bottom

    start, stop = (end + int(.04 * h), h - 1) if orientation == 'TOP' else (0, end - int(.04 * h))

    def fit(x, sign):
        yy = np.arange(start, stop, 4)
        radius = max(5, int(.018 * w))
        lo, hi = x - radius, x + radius + 1
        mat = sign * dx[yy, lo:hi]
        xx = lo + np.argmax(mat, axis=1)
        good = mat.max(axis=1) > 25
        if good.sum() < (.30 if relaxed else .5) * len(yy):
            raise ValueError('insufficient edge support')
        vx, vy, x0, y0 = cv2.fitLine(np.column_stack([xx[good], yy[good]]).astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        if abs(vy) < .9:
            raise ValueError('unexpected tilt')
        return lambda y: float(x0 + (y - y0) * vx / vy)

    lf, rf = fit(l, 1), fit(r, -1)
    margin = int(.055 * span)
    corner = int(.13 * span)
    y0, y1 = (end, h - 1) if orientation == 'TOP' else (0, end)

    def poly(points):
        arr = np.rint(points).astype(int)
        arr[:, 0] = np.clip(arr[:, 0], 0, w - 1)
        arr[:, 1] = np.clip(arr[:, 1], 0, h - 1)
        return arr

    rois = {}
    for name, f in [('left', lf), ('right', rf)]:
        rois[name] = poly([(f(y0) - margin, y0), (f(y0) + margin, y0), (f(y1) + margin, y1), (f(y1) - margin, y1)])
    le, re = lf(end), rf(end)
    for name, a, b in [('end_left', .10, .30), ('end_right', .70, .90)]:
        rois[name] = poly([(le + a * span, end - margin), (le + b * span, end - margin), (le + b * span, end + margin), (le + a * span, end + margin)])
    for name, x in [('corner_left', le), ('corner_right', re)]:
        rois[name] = poly([(x - corner, end - corner), (x + corner, end - corner), (x + corner, end + corner), (x - corner, end + corner)])
    return orientation, end, rois


def normalized_locate(gray, forced_orientation=None, relaxed=False):
    h,w=gray.shape
    if w < 600 or w == 1055:
        return _locate(gray,forced_orientation,relaxed)
    small=cv2.resize(gray,(1055,round(h*1055/w)),interpolation=cv2.INTER_AREA if w>1055 else cv2.INTER_LINEAR)
    orient,end,rois=_locate(small,forced_orientation,relaxed)
    sy=h/small.shape[0]; sx=w/small.shape[1]
    return orient,min(h-1,round(end*sy)),{k:np.rint(v*[sx,sy]).astype(int).clip([0,0],[w-1,h-1]) for k,v in rois.items()}


def locate_with_method(gray, forced_orientation=None, allow_relaxed=True):
    errors=[]
    # Prefer the original strict geometry to preserve existing model behavior.
    for method,fn,relaxed in [('native strict',_locate,False),('normalized strict',normalized_locate,False),('native relaxed',_locate,True),('normalized relaxed',normalized_locate,True)]:
        if relaxed and not allow_relaxed: continue
        if method.startswith('normalized') and (gray.shape[1]<600 or gray.shape[1]==1055): continue
        try:
            return (*fn(gray,forced_orientation,relaxed),method,'; '.join(errors))
        except ValueError as e:
            errors.append(f'{method}: {e}')
    raise ValueError('; '.join(errors))


def locate(gray, forced_orientation=None, relaxed=False):
    return locate_with_method(gray,forced_orientation,relaxed)[:3]


def build_suspicion(gray, rois):
    gray = gray.astype(np.uint8)
    h,w = gray.shape
    # Work at camera reference scale for consistent response across resolutions.
    scale = w / 1055.0
    k = max(3, int(17*scale)|1)
    g = cv2.GaussianBlur(gray,(3,3),0)
    dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))).astype(np.float32)
    heat = np.zeros_like(dark)
    union_mask = np.zeros_like(gray)
    # Exclude outside background and strongest normal boundary; keep inner separator strip.
    for name in ('left','right'):
        p=rois[name].astype(float); top,bottom=int(p[0,1]),int(p[2,1]); ys=np.arange(top,bottom+1)
        xs=np.interp(ys,[top,bottom],[(p[0,0]+p[1,0])/2,(p[2,0]+p[3,0])/2])
        sign=1 if name=='left' else -1
        for offset in range(max(2,int(3*scale)),max(4,int(25*scale))):
            xx=np.clip(np.rint(xs+sign*offset).astype(int),0,w-1)
            union_mask[ys,xx]=255
    for name in ('end_left','end_right','corner_left','corner_right'):
        p=rois[name]; m=mask_from_poly(gray.shape,p)
        # Intersect with body-side of nominal boundaries, excluding background.
        y,x=np.where(m>0)
        if len(y):
            end=int(rois['end_left'][:,1].mean()); top_view=rois['left'][0,1]>0
            le=(rois['left'][0,0]+rois['left'][1,0])/2 if top_view else (rois['left'][2,0]+rois['left'][3,0])/2
            re=(rois['right'][0,0]+rois['right'][1,0])/2 if top_view else (rois['right'][2,0]+rois['right'][3,0])/2
            ok=(x>=le+3*scale)&(x<=re-3*scale)&((y>=end+3*scale) if top_view else (y<=end-3*scale))
            union_mask[y[ok],x[ok]]=255
    heat=np.clip((dark-5)/45,0,1)*(union_mask>0)
    # Find suspicious islands inside ROIs.
    mask_vals = heat[union_mask > 0]
    if len(mask_vals) == 0:
        return heat, []
    thresh = 0.40
    binary = np.zeros_like(gray, np.uint8)
    binary[(heat >= thresh) & (union_mask > 0)] = 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    suspects = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 12:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w > gray.shape[1] * 0.18 or h > gray.shape[0] * 0.18:
            continue
        region = heat[y:y+h, x:x+w]
        mask = np.zeros((h, w), np.uint8)
        shifted = cnt.copy()
        shifted[:, :, 0] -= x
        shifted[:, :, 1] -= y
        cv2.drawContours(mask, [shifted], -1, 255, -1)
        score = float(region[mask > 0].max()) if np.any(mask) else 0.0
        cx, cy = contour_center(cnt)
        suspects.append({'bbox': [int(x), int(y), int(w), int(h)], 'center': [int(cx), int(cy)], 'score': round(score, 3)})
    suspects.sort(key=lambda d: d['score'], reverse=True)
    return heat, suspects[:8]


def render_roi_overlay(gray, rois, orientation, suspects=None):
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    line_thick = max(2, gray.shape[1] // 400)
    for name, p in rois.items():
        color = (0, 180, 255) if name.startswith('corner') else (255, 210, 0)
        cv2.polylines(out, [p.astype(np.int32)], True, color, line_thick)
        cx, cy = np.mean(p[:, 0]).astype(int), np.mean(p[:, 1]).astype(int)
        cv2.putText(out, name, (int(cx - 28), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(out, f'{orientation} | ROI', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    if suspects:
        for i, s in enumerate(suspects[:5], start=1):
            x, y, w, h = s['bbox']
            cv2.rectangle(out, (x, y), (x+w, y+h), (30, 30, 255), 2)
            cv2.putText(out, f'S{i}', (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 255), 2, cv2.LINE_AA)
    return out


def render_heatmap_overlay(gray, heat, suspects=None):
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if np.max(heat) <= 0:
        out = base
    else:
        hm = np.uint8(np.clip(heat * 255, 0, 255))
        cm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
        alpha = (0.72 * np.clip((heat - .15) / .85, 0, 1))[..., None]
        out = (base * (1-alpha) + cm * alpha).astype(np.uint8)
    cv2.putText(out, 'Suspicion Heat Map', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    if suspects:
        for i, s in enumerate(suspects[:5], start=1):
            x, y, w, h = s['bbox']
            score = s['score']
            cx, cy = s['center']
            cv2.rectangle(out, (x, y), (x+w, y+h), (255, 255, 255), 2)
            cv2.circle(out, (cx, cy), 5, (255, 255, 255), -1)
            cv2.putText(out, f'S{i}:{score:.2f}', (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def inspect_file(f, output, mode='filename', model=None):
    row = dict(filename=f.name, mode=mode)
    geom = None
    try:
        try:
            row.update(parse_filename(f))
        except ValueError as e:
            row['warning'] = str(e)
            if mode == 'filename':
                raise
        forced = row.get('filename_orientation') if mode == 'filename' else mode.upper() if mode in ('top', 'bottom') else None
        gray = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError('unreadable image')
        orient,end,rois,method,attempts=locate_with_method(gray,forced)
        row['roi_method']=method
        row['roi_attempts']=attempts  # Diagnostic only: successful fallback is localized.
        if row.get('filename_orientation') and orient != row['filename_orientation']:
            row['warning'] = '; '.join(filter(None,[row.get('warning'), 'orientation differs from filename']))

        heat, suspects = build_suspicion(gray, rois)
        if model is not None:
            from learning import features, score
            x = features(gray, rois, heat)
            row['model_score'] = round(score(model, x), 4)
            # Snapshot of the exact inference calculation; never used for classification.
            try:
                from score_details import explain
                row['score_details'] = json.dumps(explain(model, x), allow_nan=False)
            except (ValueError, TypeError, KeyError, ArithmeticError):
                pass
            row['model_version'] = model['version']
        roi_img = render_roi_overlay(gray, rois, orient, suspects)
        hm_img = render_heatmap_overlay(gray, heat, suspects)

        roi_name = f.name + '.roi.png'
        hm_name = f.name + '.heatmap.png'
        cv2.imencode('.png', roi_img)[1].tofile(output / roi_name)
        cv2.imencode('.png', hm_img)[1].tofile(output / hm_name)

        row.update(
            orientation=orient,
            end_y_px=end,
            status='LOCALIZED' if not row.get('warning') else 'REVIEW_REQUIRED',
            overlay=roi_name,
            heatmap=hm_name,
            suspect_count=len(suspects),
            max_suspect_score=max([s['score'] for s in suspects], default=0.0),
            top_suspects='; '.join([f"{s['center'][0]},{s['center'][1]}:{s['score']:.2f}" for s in suspects[:5]])
        )
        geom = {
            'orientation': orient,
            'end_y_px': end,
            'image_shape': list(gray.shape),
            'rois': {k: v.tolist() for k, v in rois.items()},
            'suspects': suspects,
        }
    except Exception as e:
        row.update(status='REVIEW_REQUIRED', error=str(e), suspect_count=0, max_suspect_score=0.0, top_suspects='')
    return row, geom


def run_batch(files, output, mode='filename', overrides=None, progress_cb=None, model=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, geometry = [], {}
    total = len(files)
    for i, f in enumerate(files, start=1):
        eff_mode = (overrides or {}).get(f.name, mode)
        row, g = inspect_file(f, output, eff_mode, model)
        rows.append(row)
        if g is not None:
            geometry[f.name] = g
        if progress_cb:
            progress_cb(i, total, f, row, output)
    with (output / 'results.csv').open('w', newline='', encoding='utf-8-sig') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (output / 'geometry.json').write_text(json.dumps(geometry, indent=2), encoding='utf-8')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--mode', choices=MODES, default='filename')
    args = ap.parse_args()
    rows = run_batch(image_files(args.input), args.output, args.mode)
    print(len(rows), 'images;', sum(r['status'] == 'LOCALIZED' for r in rows), 'localized')


if __name__ == '__main__':
    main()
