"""Experimental spatial aggregation. No model or recipe mutations."""
import numpy as np
import cv2

EXTRA=('border75_p99','border75_top5','fused_p99','fused_top5','local3_peak','cluster_peak','roi_mixed')

def spatial_stats(parts):
    # Feature centers binned onto a native 8px grid; mean combines overlapping observations.
    # This is approximate alignment, not pixel segmentation.
    from bg_benchmark import stats
    d=np.concatenate([p[0] for p in parts]);border=np.concatenate([p[3] for p in parts]);x=np.concatenate([p[1] for p in parts]);y=np.concatenate([p[2] for p in parts])
    weighted=d*np.where(border,.75,1.).astype(np.float32)
    ix=np.floor(x/8).astype(int);iy=np.floor(y/8).astype(int);x0=int(ix.min());y0=int(iy.min());ix-=x0;iy-=y0
    shape=(int(iy.max())+1,int(ix.max())+1)
    if shape[0]*shape[1]>2_000_000:raise ValueError('Spatial grid exceeds safety limit')
    sums=np.zeros(shape,np.float32);counts=np.zeros(shape,np.int32);np.add.at(sums,(iy,ix),d);np.add.at(counts,(iy,ix),1)
    valid=counts>0;grid=np.divide(sums,counts,out=np.zeros_like(sums),where=valid);f=stats(grid[valid]);w=stats(weighted)
    support=cv2.boxFilter(valid.astype(np.float32),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
    total=cv2.boxFilter(grid,-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
    local=np.divide(total,support,out=np.zeros_like(total),where=support>0);eligible=valid&(support>=3)
    # Fixed exploratory cutoff, not an image classification threshold.
    mask=(valid&(grid>=.55)).astype(np.uint8);n,labels,cc,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    sizes=cc[1:,cv2.CC_STAT_AREA];largest=int(sizes.max()) if len(sizes) else 0
    # Peak average of supported high-response components, requiring >=3 cells.
    # No isolated response is removed from the original metrics.
    sums_cc=np.bincount(labels.ravel(),weights=grid.ravel(),minlength=n);eligible_cc=sizes>=3
    cluster=float(np.max(sums_cc[1:][eligible_cc]/sizes[eligible_cc])) if eligible_cc.any() else 0.
    result=dict(border75_p99=w['p99'],border75_top5=w['top5pct_mean'],fused_p99=f['p99'],fused_top5=f['top5pct_mean'],local3_peak=float(local[eligible].max()) if eligible.any() else float(grid[valid].max()),cluster_peak=cluster,spatial_bins=int(valid.sum()),overlap_observations=int(len(d)-valid.sum()),largest_cluster_bins=largest,cluster_count=int(n-1))
    return result,(grid,valid,x0,y0)
