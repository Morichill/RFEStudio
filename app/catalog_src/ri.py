"""Offline RefractiveIndex.INFO linear optical data, wavelengths in µm.
No network dependencies. See README_RI.md for provenance and handling of gaps.
"""
from bisect import bisect_left
from contextlib import closing
from functools import lru_cache
import json
import math
from pathlib import Path
import sqlite3
import unicodedata

DB = Path(__file__).resolve().parents[1] / "data" / "ri.sqlite"

def _db():
    db = sqlite3.connect(DB.as_uri()+"?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)

def info():
    with _db() as db:
        return dict(db.execute('SELECT key,value FROM meta'))

def _filter(query, shelf):
    terms = ''.join(c for c in unicodedata.normalize("NFKD",str(query or '').casefold()) if not unicodedata.combining(c)).split()
    if len(terms)>32: raise ValueError("Уточните запрос (до 32 слов).")
    clauses = ['instr(terms,?)>0'] * len(terms)
    if shelf:
        clauses.append('shelf=?')
        terms.append(str(shelf))
    return (' WHERE '+' AND '.join(clauses) if clauses else ''), terms

def search(query='', limit=100, offset=0, shelf=''):
    where, args = _filter(query,shelf)
    q = str(query or '').strip()
    order = 'ORDER BY (id=? COLLATE NOCASE) DESC,(book=? COLLATE NOCASE) DESC,(instr(lower(name),lower(?))>0) DESC,rowid'
    with _db() as db:
        rs=db.execute('SELECT id,shelf,book,name,lo,hi,has_n,has_k FROM labels'+where+' '+order+' LIMIT ? OFFSET ?',args+[q,q,q,int(limit),max(0,int(offset))])
        return [dict(row) for row in rs]

def count(query='', shelf=''):
    where, args = _filter(query,shelf)
    with _db() as db:
        return db.execute('SELECT count(*) FROM labels'+where,args).fetchone()[0]

def shelves():
    with _db() as db:
        return [row[0] for row in db.execute('SELECT DISTINCT shelf FROM labels ORDER BY shelf')]

def details(id):
    with _db() as db:
        row=db.execute('''SELECT m.id,m.shelf,m.book,m.name,m.lo,m.hi,m.has_n,m.has_k,m.source,m.comments,l.warning,l.path
          FROM materials m JOIN labels l ON m.id=l.id WHERE m.id=?''',(id,)).fetchone()
        if row is None: raise ValueError(f'Материал {id} отсутствует в базе.')
        return dict(row)

@lru_cache(maxsize=64)
def _load(id):
    with _db() as db:
        row=db.execute('SELECT lo,hi,has_n,has_k,data FROM materials WHERE id=?',(id,)).fetchone()
        if row is None: raise ValueError(f'Материал {id} отсутствует в базе.')
        return *row[:4],json.loads(row[4])

def _dispersion(t,c,x):
    """Eqs. 1–9, database/doc/Dispersion formulas.pdf (2014-06-29)."""
    z=x*x
    v=c[0]
    if t in (1,2):
        for i in range(1,len(c),2):
            v+=c[i]*z/(z-c[i+1]**(2 if t==1 else 1))
        return math.sqrt(1+v)
    if t in (3,4,5):
        if t==4:
            for i in (1,5):
                v+=c[i]*x**c[i+1]/(z-c[i+2]**c[i+3])
        for i in range(9 if t==4 else 1,len(c),2):
            v+=c[i]*x**c[i+1]
        return v if t==5 else math.sqrt(v)
    if t==6:
        return 1+v+sum(c[i]/(c[i+1]-1/z) for i in range(1,len(c),2))
    if t==7:
        u=1/(z-0.028)
        return v+c[1]*u+c[2]*u*u+sum(c[i]*z**(i-2) for i in range(3,len(c)))
    if t==8:
        u=v+c[1]*z/(z-c[2])+c[3]*z
        return math.sqrt((1+2*u)/(1-u))
    if t==9:
        return math.sqrt(v+c[1]/(z-c[2])+c[3]*(x-c[4])/((x-c[4])**2+c[5]))
    raise ValueError(f'Неизвестный тип формулы {t}.')

def _inside(x,lo,hi):
    if not math.isfinite(x) or x<=0 or (x<lo and not math.isclose(x,lo,rel_tol=1e-12)) or (x>hi and not math.isclose(x,hi,rel_tol=1e-12)):
        raise ValueError(f'λ = {x:.7g} мкм вне диапазона {lo:.7g}…{hi:.7g} мкм.')
    return max(lo,min(hi,x))

def _read(data, wavelength_um):
    n=k=None
    for block in data:
        kind=block['type']
        if kind.startswith('formula '):
            x=_inside(wavelength_um,block['lo'],block['hi'])
            try:
                n=_dispersion(int(kind.split()[-1]),block['coefficients'],x)
            except (ArithmeticError,IndexError,ValueError,TypeError) as err:
                raise ValueError(f'Неприменимая формула при λ = {x:g} мкм.') from err
        else:
            samples=block['data']
            x=_inside(wavelength_um,samples[0][0],samples[-1][0])
            j=bisect_left(samples,[x])
            b=samples[j]
            a=samples[max(0,j-1)]
            t=0 if b[0]==a[0] else (x-a[0])/(b[0]-a[0])
            if kind=='tabulated nk':
                if n is None: n=a[1]+(b[1]-a[1])*t
                k=a[2]+(b[2]-a[2])*t
            elif kind=='tabulated n':
                n=a[1]+(b[1]-a[1])*t
            elif kind=='tabulated k':
                k=a[1]+(b[1]-a[1])*t
            else:
                raise ValueError(f'Неизвестный формат {kind}.')
    if not all(v is None or math.isfinite(v) for v in (n,k)):
        raise ValueError('Некорректные n, k.')
    return n,k

def evaluate(data,wavelength_um):
    """Evaluate decoded blocks, with lossless approximation for n-only."""
    n,k=_read(data,float(wavelength_um))
    if n is None: raise ValueError('Доступно только k. Задайте показатель преломления n.')
    return n,0.0 if k is None else k

def nk(id,wavelength_um):
    lo,hi,has_n,has_k,data=_load(id)
    if not has_n:
        if has_k: raise ValueError(f'{id} содержит только k. Требуется n.')
        raise ValueError(f'{id} содержит неполную формулу n.')
    try:
        return evaluate(data,_inside(float(wavelength_um),lo,hi))
    except ValueError as exc:
        raise ValueError(f'{id} · {exc}') from exc

def curve(id,points=200):
    """Plot samples as [λ in µm,n,k]. Missing quantities are JSON null."""
    lo,hi,has_n,has_k,data=_load(id)
    if not (has_n or has_k): raise ValueError(f'{id} содержит неполную формулу n.')
    pts=max(2,min(10000,int(points))) if lo!=hi else 1
    out=[]
    for j in range(pts):
        u=j/max(1,pts-1)
        w=lo*math.exp(math.log(hi/lo)*u) if hi/lo>10 else lo+(hi-lo)*u
        try: n,k=_read(data,w)
        except ValueError: n=k=None
        out.append([w,n,k])
    return out


def n2_references():
    """Original records, kept separate from the linear optical model."""
    with _db() as db:
        return [dict(row) for row in db.execute('SELECT id,title,path,yaml FROM nonlinear ORDER BY title')]
