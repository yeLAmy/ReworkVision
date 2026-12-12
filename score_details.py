"""Read-only explanation of the existing logistic regression calculation."""
import numpy as np

ROI_NAMES = ('Left Edge', 'Right Edge', 'End Left', 'End Right', 'Corner Left', 'Corner Right')
FEATURE_NAMES = ('P99', 'P99.9', 'Mean', 'Anomaly ratio')

def explain(model, x):
    x=np.asarray(x,dtype=float)
    z=np.clip((x-np.array(model['mean']))/np.array(model['std']),-8,8)
    terms=z*np.array(model['weights'])
    if terms.shape!=(24,) or not np.isfinite(terms).all():
        raise ValueError('Invalid score explanation features')
    bias=float(model['bias']); raw=float(z@np.array(model['weights'])+bias)
    return {'roi':terms.reshape(6,4).sum(axis=1).tolist(), 'terms':terms.reshape(6,4).tolist(), 'features':x.reshape(6,4).tolist(), 'bias':bias, 'logit':raw, 'score':float(1/(1+np.exp(-np.clip(raw,-30,30)))), 'version':model['version']}
