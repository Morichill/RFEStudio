"""Rebuild the offline materials file. Only this build tool needs PyYAML.
Run from app: python catalog_src/build_ri.py path/to/upstream.zip
A local copy of https://github.com/polyanskiy/refractiveindex.info-database
is used directly, with no network or disk extraction.
"""
from pathlib import Path, PurePosixPath
import html, sys, json, sqlite3, re, hashlib, zipfile, unicodedata
import yaml
from collections import Counter
import math

def plain(text):
    text = re.sub(r'<a\b[^>]*href="([^"]*)"[^>]*>(.*?)</a>',r'\2 (\1)',str(text or ''),flags=re.I|re.S)
    text = re.sub(r'<br\s*/?>', ' ', text, flags=re.I)
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', '', text)).split())

def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(',',':'), allow_nan=False, default=str)

def parse(doc):
    records, ranges, alerts = [], {}, []
    invalid = False
    for part in doc['DATA']:
        kind = part['type']
        if kind.startswith('formula '):
            lo,hi = map(float,part['wavelength_range'].split())
            coeff = [float(f) for f in str(part['coefficients']).split()]
            if kind in ('formula 1', 'formula 2', 'formula 3', 'formula 4', 'formula 5', 'formula 6') and len(coeff)%2==0:
                invalid = True
                alerts.append('В первоисточнике неполная пара коэффициентов. Расчёт n отключён.')
            ranges['n']=[lo,hi]
            records.append(dict(type=kind,lo=lo,hi=hi,coefficients=coeff))
        elif kind in ('tabulated n','tabulated k','tabulated nk'):
            table = {}
            rows = 0
            for line in part['data'].splitlines():
                if not line.strip(): continue
                nums = [float(x) for x in line.split()]
                assert len(nums)==len(kind.split()[-1])+1 and all(map(math.isfinite,nums))
                table[nums[0]] = nums
                rows += 1
            if len(table)!=rows:
                alerts.append('При повторении длины волны взята последняя запись.')
            grid = sorted(table)
            for axis in kind.split()[-1]:
                ranges[axis] = [grid[0],grid[-1]]
            records.append(dict(type=kind,lo=grid[0],hi=grid[-1],data=[table[x] for x in grid]))
        else:
            raise ValueError(f'Unsupported DATA type: {kind}')
    lo,hi = max(v[0] for v in ranges.values()),min(v[1] for v in ranges.values())
    if lo > hi:
        alerts.append('Диапазоны n и k не пересекаются. Доступно только n, для расчёта k = 0.')
        lo,hi = ranges['n']
        records = [r for r in records if r['type']!='tabulated k']
        ranges.pop('k')
    flags=(int('n' in ranges and not invalid),int('k' in ranges))
    if flags==(1,0) and not alerts:
        alerts.append('Данных k нет. Принято k = 0, поглощение этого материала не учитывается.')
    elif flags==(0,1):
        alerts.append('Только k. Для расчёта требуется показатель преломления n.')
    return lo,hi,*flags,pack(records),' '.join(alerts)

def build(source, destination):
    destination.parent.mkdir(exist_ok=True,parents=True)
    tmp = destination.with_suffix('.building')
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    db.executescript("""
    PRAGMA page_size=4096;
    CREATE TABLE meta (key TEXT PRIMARY KEY,value TEXT);
    CREATE TABLE materials(id TEXT PRIMARY KEY, shelf TEXT, book TEXT, name TEXT, lo REAL, hi REAL, has_n INTEGER, has_k INTEGER, source TEXT, comments TEXT, data TEXT);
    CREATE TABLE labels(id TEXT PRIMARY KEY, shelf TEXT, book TEXT, name TEXT, lo REAL, hi REAL, has_n INTEGER, has_k INTEGER, terms TEXT, path TEXT, warning TEXT);
    CREATE TABLE records(path TEXT PRIMARY KEY, conditions TEXT, properties TEXT);
    CREATE TABLE nonlinear(id TEXT PRIMARY KEY, title TEXT, path TEXT, yaml TEXT);
    CREATE INDEX by_shelf ON labels(shelf);
    """)
    z = zipfile.ZipFile(source)
    root = next(k[:-len('catalog-nk.yml')] for k in z.namelist() if k.endswith('/database/catalog-nk.yml'))
    def yread(path):
        return yaml.load(z.read(root+path),Loader=getattr(yaml,'CSafeLoader',yaml.SafeLoader))
    def pages(catalog):
        out = {}
        for shelf in yread(catalog):
            for book in shelf.get('content', []):
                for page in book.get('content', []):
                    if 'data' not in page: continue
                    key = f"{shelf['SHELF']}/{book['BOOK']}/{page['PAGE']}"
                    rel = PurePosixPath(page['data']).as_posix()
                    if key in out:
                        if out[key][0]!=rel: key += '-'+PurePosixPath(rel).stem
                    out[key] = (rel, plain(book['name']),plain(page['name']))
        return out
    n2=pages('catalog-n2.yml')
    assert len(set(v[0] for v in n2.values()))==sum(p.endswith('.yml') and '/n2/' in p for p in z.namelist())
    for key,(path,book,name) in n2.items():
        db.execute('INSERT INTO nonlinear VALUES(?,?,?,?)',(key,book+' · '+name,path,z.read(root+'data/'+path).decode('utf-8-sig')))
    cats=pages('catalog-nk.yml')
    linear_files={p[len(root+'data/'):] for p in z.namelist() if p.startswith(root+'data/') and p.endswith('.yml') and not p.endswith('about.yml') and '/n2/' not in p}
    missing=sorted(linear_files-{v[0] for v in cats.values()})
    for path in missing:
        s,b,_,file=path.split('/')
        key='/'.join([s,b,Path(file).stem])
        if key in cats:
            assert cats[key][0]=='main/As2S3/nk/Synowicki.yml' and b in ('ZrO2','MgO')
            cats[key] = (path,*cats[key][1:])
        else:
            cats[key] = (path,b,Path(file).stem+' *')
    counts, records = Counter(), set()
    for key,(path,bookname,pagename) in cats.items():
        doc=yread('data/'+path)
        lo,hi,n,k,data,warning=parse(doc)
        conditions,properties = doc.get('CONDITIONS',{}),doc.get('PROPERTIES',{})
        if path not in records:
            db.execute('INSERT INTO records VALUES (?,?,?)',(path,pack(conditions),pack(properties)))
            records.add(path)
        shelf,book,page=key.split('/')
        title=bookname+' · '+pagename if pagename!=bookname else bookname
        citation=plain(doc.get('REFERENCES'))
        note=plain(doc.get('NOTES',doc.get('COMMENTS')))
        if path in missing:
            note+=' * Использован файл конкретного материала вместо ошибочной ссылки в оглавлении.'
        if conditions:
            note+=' '+' · '.join(f'{name} = {value}' for name,value in conditions.items())
        note=' '.join(s for s in [warning,note.strip()] if s)
        db.execute('INSERT INTO materials VALUES (?,?,?,?,?,?,?,?,?,?,?)',(key,shelf,book,title,lo,hi,n,k,citation,note,data))
        text=' '.join([key,path,title,citation,note])
        terms=''.join(c for c in unicodedata.normalize('NFKD',text.casefold()) if not unicodedata.combining(c))
        db.execute('INSERT INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?)',(key,shelf,book,title,lo,hi,n,k,terms,path,warning))
        counts[n,k]+=1
    assert records==linear_files
    info={'upstream':'https://github.com/polyanskiy/refractiveindex.info-database','revision':z.comment.decode(),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'license':'CC0 1.0','linear_sets':str(len(records)),'linear_cards':str(len(cats)),'nonlinear_sets':str(len(n2)),'catalog_extras':pack(missing)}
    print(info,counts)
    db.executemany('INSERT INTO meta VALUES (?,?)',info.items())
    db.commit()
    assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    db.close()
    tmp.replace(destination)

if __name__=='__main__':
    build(Path(sys.argv[1]), Path(__file__).resolve().parents[1]/'data'/'ri.sqlite')
