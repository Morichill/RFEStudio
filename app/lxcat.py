"""Local LXCat/BOLSIG+ text blocks. Energy in eV, cross section in m²."""
import math,re
import numpy as np

CHANNELS = ('elastic','excitation','impact','stage1','stage2','stage3')
KINDS = ('ELASTIC','EXCITATION')+('IONIZATION',)*4
LIMIT = 16384


def verify(row):
    if not isinstance(row,dict) or row.get('kind') not in KINDS:
        raise ValueError('Неизвестный процесс LXCat.')
    for key in ('source','target','notes'):
        if not isinstance(row.get(key,''),str) or len(row.get(key,''))>2048:
            raise ValueError('Проверьте описание LXCat.')
    data,t = row.get('data'),row.get('threshold')
    if not isinstance(data,list) or not 2<=len(data)<=LIMIT or type(t) not in (int,float) or not 0<=t<=1e7:
        raise ValueError('LXCat требует порог и 2–16384 строки.')
    prev = -1
    for pair in data:
        if (not isinstance(pair,list) or len(pair)!=2 or any(type(x) not in (int,float) for x in pair)
                or not prev<pair[0]<=1.e9 or not 0<=pair[0] or not 0<=pair[1]<=1.e-12):
            raise ValueError('LXCat требует возрастающую энергию в эВ и неотрицательное сечение в м².')
        prev = pair[0]
    if t>=prev or (row['kind']=='ELASTIC')!=(t==0):
        raise ValueError('Порог LXCat не согласован с процессом или диапазоном энергий.')


def validate(tables):
    if not isinstance(tables,dict):
        raise ValueError('Проверьте таблицы LXCat.')
    for key,row in tables.items():
        verify(row)
        if key not in CHANNELS or row['kind']!=KINDS[CHANNELS.index(key)]:
            raise ValueError('Процесс LXCat не соответствует выбранному каналу.')


def preview(d):
    raw,name = d.get('text'),d.get('name','')
    if not isinstance(raw,str) or len(raw)>8*2**20 or not isinstance(name,str):
        raise ValueError('Нужен текстовый экспорт LXCat до 8 МиБ.')
    lines = [x.strip() for x in raw.lstrip('\ufeff').splitlines() if x.strip()]
    blocks,skipped,source = [],[],name[:256]
    total = i = 0
    def number(x):
        return float(x.replace('D','E').replace('d','e'))
    while i<len(lines):
        key = lines[i].upper()
        i += 1
        if key.startswith('DATABASE:'):
            source = name[:256]+' · '+lines[i-1][:512]
        if key not in KINDS:
            if key in ('EFFECTIVE','MOMENTUM','ATTACHMENT','ROTATION','VIBRATION','SUPERELASTIC'):
                skipped.append(key)
            continue
        start = i
        try:
            target = lines[i]
            value = number(lines[i+1].split()[0])
            if not math.isfinite(value) or value<0:
                raise ValueError()
            i += 2
            notes = []
            while not re.fullmatch('-{5,}',lines[i]):
                if lines[i].upper() in KINDS:
                    raise ValueError()
                if lines[i].upper().startswith('COLUMNS:'):
                    units = lines[i].lower().replace('²','2').replace('^','')
                    if not re.search(r'\bev\b',units) or not re.search(r'\bm2\b',units):
                        raise ValueError()
                notes.append(lines[i])
                i += 1
            i += 1
            data = []
            while not re.fullmatch('-{5,}',lines[i]):
                pair = lines[i].split()
                if len(pair)!=2 or len(data)>=LIMIT:
                    raise ValueError()
                data.append(list(map(number,pair)))
                i += 1
            i += 1
        except (ValueError,IndexError):
            raise ValueError(f'Проверьте заголовок, разделители и две колонки (эВ, м²) блока {key} около строки {start}.') from None
        if '<->' in target or '<=>' in target:
            if key!='EXCITATION':
                skipped.append(key+' reversible')
                continue
            target += ' (forward only)'
            notes.insert(0,'Только прямое возбуждение, без обратной реакции.')
        row = dict(kind=key,target=target,threshold=0. if key=='ELASTIC' else value,
                   source=source,notes='\n'.join(notes)[:2048],data=data)
        verify(row)
        blocks.append(row)
        total += len(data)
        if total>200000 or len(blocks)>512:
            raise ValueError('Выберите меньше процессов LXCat.')
    if not blocks:
        raise ValueError('Нет поддерживаемых прямых каналов ELASTIC, EXCITATION или IONIZATION.')
    return dict(rows=blocks,skipped=skipped[:512])


def pack(s):
    tables = s.get('lxcat',{})
    # (offset,count,threshold,fallback) descriptors followed by interleaved pairs.
    head,body = [],[]
    for index,key in enumerate(CHANNELS):
        row = tables.get(key,{})
        data = row.get('data',[])
        threshold = [0.,0.,s.get('threshold_eV',15.),*s.get('ion_thresholds',[30.,50.,80.])][index]
        cross = [s.get('elastic_m2',0.),0.,s.get('impact_m2',0.),*s.get('ion_cross',[0.]*3)][index]
        head.extend((24+len(body),len(data),row.get('threshold',threshold),cross))
        for pair in data:
            body.extend(pair)
    return np.array(head+body,dtype=float)


def sigma(table,idx,ev):
    offset,count,threshold,constant = table[4*idx:4*idx+4]
    if count:
        x,y = table[int(offset):int(offset+2*count)].reshape(-1,2).T
        constant = np.interp(ev,x,y,left=0.,right=0.)
    return np.where((ev>threshold)|(idx==0),constant,0.)
