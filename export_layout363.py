"""Folder layout only: does not alter labels or selection."""
from pathlib import Path
FLAGGED=('Need Review','High NG Candidate')
def category_folder(category,merge=False):
    if category not in ('OK Candidate',*FLAGGED):raise ValueError('Unknown category')
    return 'Flagged Images' if merge and category in FLAGGED else category
def destination(root,category,view,merge=False,split=True):
    p=Path(root)/category_folder(category,merge)
    return p/(view if view in ('TOP','BOTTOM') else 'UNKNOWN') if split else p
