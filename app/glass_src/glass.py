"""Read-only lookups. T, R and SHGC are fractions. Thickness in mm, wavelengths in µm."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

DB = Path(__file__).resolve().parents[1] / 'data' / 'glass.sqlite'


def connect():
    return closing(sqlite3.connect(DB.as_uri() + '?mode=ro', uri=True))


def _filter(query, shelf):
    clauses, params = [], []
    if shelf:
        clauses.append('shelf = ?')
        params.append(shelf)
    for word in str(query or '').casefold().replace('ё','е').split()[:16]:
        clauses.append('instr(keywords, ?) > 0')
        params.append(word)
    return (' WHERE ' + ' AND '.join(clauses) if clauses else ''), params


def search(query='', limit=100, offset=0, shelf=''):
    where, params = _filter(query, shelf)
    with connect() as db:
        return [json.loads(row[0]) for row in db.execute(
            'SELECT summary FROM glazing' + where + ' ORDER BY rowid LIMIT ? OFFSET ?',
            params + [min(10000,max(0,int(limit))), max(0,int(offset))])]


def count(query='', shelf=''):
    where, params = _filter(query, shelf)
    with connect() as db:
        return db.execute('SELECT COUNT(*) FROM glazing' + where, params).fetchone()[0]


def details(id):
    with connect() as db:
        row = db.execute('SELECT summary, extra FROM glazing WHERE id=?',(id,)).fetchone()
        if row is None:
            raise ValueError(f'Нет записи об остеклении {id}')
        record={**json.loads(row[0]), **json.loads(row[1])}
        preset=_rubin_preset(record)
        if preset:
            record['preset']=preset
            record['comments']+=' '+PRESET_NOTICE
        return record


def shelves():
    with connect() as db:
        return [r[0] for r in db.execute(
            'SELECT shelf FROM glazing GROUP BY shelf ORDER BY MIN(rowid)')]


PRESET_NOTICE = ('Для TMM доступна приближённая модель по данным M. Rubin (1985). '
                 'Толщины взяты из карточки. n,k выбраны по классу стекла. '
                 'Для газа принято n = 1 и k = 0. Расчёт может отличаться от справочных значений.')
RUBIN = {
    'CLEAR ': ('clear','#8ab7dc'),
    'LOW IRON ': ('lowiron','#93cbd5'),
    'GREEN ': ('green','#4faa82'),
    'BRONZE ': ('bronze','#bb845c'),
    'GREY ': ('grey','#8795a7')
}


def _rubin_preset(record):
    """Only uncoated, matched EnergyPlus classes. Do not infer n,k from T or R."""
    if record['shelf'] not in ('unit','glass'):
        return None
    preset=[]
    for layer in record['layer_data']:
        name=layer['name']
        if layer['kind']=='gas':
            mat=dict(id='constant',n=1,k=0)
            color='#c9d8ea'
            title=name+' · n≈1'
        else:
            match=next((v for k,v in RUBIN.items() if name.startswith(k)),None)
            if not match:
                return None
            code,color=match
            mat='glass/soda-lime/Rubin-'+code
            title=name+' · Rubin'
        preset.append(dict(name=title,mat=mat,color=color,shape='film',x=180,y=120,
                           thickness=round(layer['thickness_mm']*1e6),incoherent=True))
    return preset or None
