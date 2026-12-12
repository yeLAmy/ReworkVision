"""Read-only educational adapters for the real inspection decision functions."""
import json
import advanced,compact_inspection as compact
def simulate(mode,c,lo,hi,legacy,ml,rule,quality=True,support=1.):
    c={**c,'mode':mode};row={'status':'LOCALIZED' if quality else 'FAILED','geometry_valid':quality,'model_score':legacy,'decision_mode':mode,'advanced_details':json.dumps({'settings':c,'ml_score':ml,'ml_type':c['model_type'],'rule_score':rule,'support':support})}
    return compact.classify_row(row,'educational-example.jpg',lo,hi)

def ramp(x):return max(0.,min(1.,(x-.5)/.5))
def geometry(c,i,o,b,k):
    scores={'edge':ramp(max(i,.65*o)/c['edge_limit']),'blob':ramp(b/c['blob_limit']),'curvature':ramp(k/c['curvature_limit'])}
    return scores,max((scores[t] for t in c['tools']),default=0.)

