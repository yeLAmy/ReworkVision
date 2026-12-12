"""Per-run durable inspection journal, immutable input order and audited human labels."""
import sqlite3,json,time
from pathlib import Path
from comparison_checkpoint import digest,bind,read,lock

def dump(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,sort_keys=True)
class Store:
    def __init__(self,folder):
        self.folder=Path(folder);self.db=sqlite3.connect(self.folder/'inspection.sqlite3',timeout=10);self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL');self.db.executescript('''CREATE TABLE IF NOT EXISTS images (idx INTEGER PRIMARY KEY,path TEXT NOT NULL,sha TEXT NOT NULL,cell TEXT NOT NULL,orientation TEXT NOT NULL,alias_of INTEGER, ml TEXT,dl TEXT);CREATE TABLE IF NOT EXISTS human_review (id INTEGER PRIMARY KEY AUTOINCREMENT,idx INTEGER NOT NULL,label TEXT NOT NULL,reviewer TEXT NOT NULL,notes TEXT NOT NULL,ts REAL NOT NULL);CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT NOT NULL);CREATE INDEX IF NOT EXISTS cell_idx ON images(cell);''')
    def __enter__(self):return self
    def __exit__(self,*a):self.db.close()
    def get(self,k,default=None):
        r=self.db.execute('SELECT value FROM meta WHERE key=?',(k,)).fetchone();return json.loads(r[0]) if r else default
    def put(self,k,v):
        with self.db:self.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',(k,dump(v)))
    def initialize(self,files,parser,stop):
        if self.get('initialized'):
            rows=self.all()
            if [r['path'] for r in rows]!=[str(p) for p in files]:raise ValueError('Input list changed; resume from original run scope')
            for r in rows:
                if stop():raise InterruptedError('Paused during source verification')
                if digest(r['path'])!=r['sha']:raise ValueError('Source changed: '+r['path'])
            return
        seen={};rows=[]
        for i,p in enumerate(files):
            if stop():raise InterruptedError('Paused during input inventory')
            sha=digest(p)
            try:m=parser(p);cell=m.get('cell_id','');o=m.get('filename_orientation','')
            except Exception:cell=o=''
            key=(sha,cell.upper(),o);alias=seen.get(key) if cell and o in ('TOP','BOTTOM') else None
            if alias is None:seen[key]=i
            rows.append((i,str(p),sha,cell,o,alias))
        with self.db:
            self.db.executemany('INSERT INTO images(idx,path,sha,cell,orientation,alias_of) VALUES (?,?,?,?,?,?)',rows);self.db.execute('INSERT INTO meta VALUES (?,?)',('initialized','true'))
    def all(self):return [dict(r) for r in self.db.execute('SELECT * FROM images ORDER BY idx')]
    def ml(self,idx,rec):
        with self.db:self.db.execute('UPDATE images SET ml=? WHERE idx=?',(dump(rec),idx))
    def dl(self,records):
        with self.db:self.db.executemany('UPDATE images SET dl=? WHERE idx=?',[(dump(r),i) for i,r in records])
    def label(self,idx,label,reviewer,notes=''):
        if label not in ('OK','NG','CLEAR') or not reviewer.strip():raise ValueError('Manual label and reviewer required')
        if not self.db.execute('SELECT 1 FROM images WHERE idx=? AND ml IS NOT NULL AND alias_of IS NULL',(idx,)).fetchone():raise ValueError('Only inspected original images can be labeled')
        with self.db:self.db.execute('INSERT INTO human_review(idx,label,reviewer,notes,ts) VALUES (?,?,?,?,?)',(idx,label,reviewer.strip(),notes,time.time()))
    def labels(self):return [dict(r) for r in self.db.execute('SELECT h.*,i.path,i.sha,i.cell,i.orientation FROM human_review h JOIN images i ON h.idx=i.idx ORDER BY h.id')]

class HistoryIndex:
    """Cross-run identity index. Never reuses scores or removes new work automatically."""
    def __init__(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);self.db=sqlite3.connect(path,timeout=10);self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL');self.db.executescript('''CREATE TABLE IF NOT EXISTS completed (sha TEXT NOT NULL,cell TEXT NOT NULL,orientation TEXT NOT NULL,run TEXT NOT NULL,config TEXT NOT NULL,path TEXT NOT NULL,ts REAL NOT NULL,PRIMARY KEY(sha,cell,orientation,run));CREATE INDEX IF NOT EXISTS prior_idx ON completed(sha,cell,orientation,ts DESC);''')
    def __enter__(self):return self
    def __exit__(self,*a):self.db.close()
    def matches(self,rows,run,config):
        result=[]
        for r in rows:
            if r['alias_of'] is not None or not r['cell'] or r['orientation'] not in ('TOP','BOTTOM'):continue
            hits=self.db.execute('SELECT run,config,path FROM completed WHERE sha=? AND cell=? AND orientation=? AND run<>? ORDER BY ts DESC',(r['sha'],r['cell'].upper(),r['orientation'],str(run)))
            prior=next((x for x in hits if (Path(x['run'])/'shadow_summary.json').is_file()),None)
            if prior:result.append(dict(path=r['path'],sha256=r['sha'],cell_id=r['cell'],orientation=r['orientation'],prior_run=prior['run'],prior_path=prior['path'],same_configuration=prior['config']==config))
        return result
    def index(self,rows,run,config):
        with self.db:self.db.executemany('INSERT OR REPLACE INTO completed VALUES (?,?,?,?,?,?,?)',[(r['sha'],r['cell'].upper(),r['orientation'],str(run),config,r['path'],time.time()) for r in rows if r['alias_of'] is None and r['ml'] and r['cell'] and r['orientation'] in ('TOP','BOTTOM')])
