"""Rebuild glass.sqlite without internet, external packages or optical solver."""
import csv
import json
import re
import sqlite3
import zipfile
from bisect import bisect_left
from pathlib import Path

HERE = Path(__file__).resolve().parent
EP = 'https://github.com/NatLabRockies/EnergyPlus/blob/cc6be48faf63fd5e2392cb59c7fb0915599fa9d1/datasets/'
WCE = 'https://github.com/LBNL-ETA/Windows-CalcEngine/blob/c75353862b10b127d2bc2aaffffc11d4c1b86300/src/helper/optical/spectralSampleData.cpp'
PYWC = 'https://github.com/LBNL-ETA/pyWinCalc/blob/a55b86617ed36fb527a750a34d9a93bc9830512a/examples/products/'
BTAP = 'https://github.com/NatLabRockies/openstudio-standards/blob/83b1e64c6f130f02b48c8b3ad4eeb3eb4da41663/lib/openstudio-standards/btap/common_resources/materials_glazing.csv'


def get(file):
    return INPUT[file]


def idf(file):
    for line in re.sub('!.*','',get(file)).split(';'):
        if line.strip():
            yield [v.strip() for v in line.split(',')]


def numbers(file):
    for line in get(file).splitlines():
        if line.strip() and line.strip()[0].isdigit():
            yield list(map(float,line.split()))


def combine(a,b):
    # Reciprocal sheets with Rf != Rb. Intensities, no phase propagation.
    t,rf,rb = a
    u,sf,sb = b
    denom = 1 - rb * sf
    return (t*u/denom, rf + t*t*sf/denom, sb + u*u*rb/denom)


def sample(rows, w):
    idx=bisect_left(rows, [w])
    if idx<len(rows) and rows[idx][0]==w:
        return rows[idx][1:]
    if idx==0 or idx==len(rows):
        raise ValueError(f'Нет данных на {w} мкм')
    a,b=rows[idx-1], rows[idx]
    t=(w-a[0])/(b[0]-a[0])
    return [x+t*(y-x) for x,y in zip(a[1:],b[1:])]


def spectrum_weights():
    global_sun=list(numbers('ASTM G173 AM1_5 37 Tilt Global Full Spectrum.ssp'))
    sun=[[w,g] for w,g in global_sun if .30<=w<=2.5]
    y=dict(numbers('CIE 1931 1nm Y.dsp'))
    d65=dict(numbers('CIE Illuminant D65 1nm.ssp'))
    day=[[w/1000,d65[w]*y[w]] for w in range(380,781)]
    return dict(solar=sun, visible=day)


def band_values(spec, weights):
    # Integration by trapezoids over the combined data and reference grid.
    lo, hi=weights[0][0],weights[-1][0]
    if spec[0][0]>lo or spec[-1][0]<hi:
        return [None]*3
    grid=sorted({w for w,_ in weights} | {r[0] for r in spec if lo<r[0]<hi})
    total=[0.0]*4
    for i,w in enumerate(grid):
        x0=grid[max(0,i-1)]
        x1=grid[min(i+1,len(grid)-1)]
        wt=sample(weights,w)[0]*(x1-x0)*0.5
        for j,c in enumerate([1]+sample(spec,w)):
            total[j]+=wt*c
    return [round(v/total[0],7) for v in total[1:]]


TAGS={'CLEAR':'прозрачное бесцветное','CLR':'прозрачное бесцветное','BRONZE':'бронзовое бронза',
      'GREEN':'зелёное зеленое','BLUE':'синее голубое','GREY':'серое','LOW IRON':'осветленное маложелезистое',
      'REF ':'зеркальное отражающее','LOE':'энергосберегающее низкоэмиссионное low-e','BLEACHED':'обесцвеченное',
      'COLORED':'окрашенное','TINT':'тонированное','POLY':'плёнка','AIR':'воздух','ARGON':'аргон',
      'KRYPTON':'криптон','DBL':'однокамерный двухстекольный','TRP':'двухкамерный трехстекольный',
      'QUADRUPLE':'трехкамерный','ECABS':'электрохромное','ECREF':'электрохромное',
      'ELEC':'электрохромное','SGL':'одинарное','PYR':'пиролитическое'}
KEYS='solar_t solar_r solar_rb visible_t visible_r visible_rb ir_t emissivity_f emissivity_b conductivity'.split()


def save(db, id_, shelf, name, source, comments, layer_data, spectrum=None, **values):
    spectrum = spectrum or []
    info=dict.fromkeys(KEYS + ['u_value','shgc','lo','hi'])
    info.update(values)
    layers=[layer['name'] for layer in layer_data]
    th=[layer.get('thickness_mm') for layer in layer_data]
    thick=round(sum(th),6) if th and None not in th else None
    if spectrum:
        assert all(r[0]<s[0] for r,s in zip(spectrum,spectrum[1:]))
        assert all(len(r)==4 and all(0<=item<=1 for item in r[1:]) for r in spectrum)
        info.update(lo=spectrum[0][0],hi=spectrum[-1][0])
        for band,weights in WEIGHTS.items():
            vals=band_values(spectrum,weights)
            info.update(zip([band+'_t',band+'_r',band+'_rb'],vals))
        comments+=' Интегралы по ASTM G173 AM1.5G (300–2500 нм) и D65 · V(λ) (380–780 нм).'
        if info['solar_t'] is None:
            comments+=' Неполное покрытие солнечного диапазона. Солнечный интеграл пропущен.'
        excess=max(t+max(r,b)-1 for _,t,r,b in spectrum)
        if excess>1e-8:
            comments+=f' В исходных точках T + R превышает 1 до {excess:.4f}. Значения сохранены.'
    summary=dict(id='gl:'+id_,shelf=shelf,name=name,thickness_mm=thick,layers=layers,**info)
    extra=dict(layer_data=layer_data,source=source,comments=comments,spectrum=spectrum)
    title=' '.join([name]+layers)
    aliases=' '.join(v for k,v in TAGS.items() if k in title.upper())
    theme={'glass':'стекло пленка','unit':'остекление стеклопакет','window':'окно окна','spectral':'спектр NFRC','model':'модель стеклопакет'}[shelf]
    terms=' '.join([summary['id'],title,aliases,shelf,theme,comments]).casefold().replace('ё','е')
    dump=lambda x:json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    db.execute('INSERT INTO glazing VALUES (?,?,?,?,?)',(summary['id'],shelf,terms,dump(summary),dump(extra)))


def energyplus(db):
    sheets={}
    for i,(_,name,_,_,thick,*v) in enumerate(idf('WindowGlassMaterials.idf'),start=1):
        params=dict(zip(KEYS,map(float,v)))
        sheet=dict(kind='glass',name=name,thickness_mm=round(float(thick)*1000,6),**params)
        sheets[name]=sheet
        save(db,f'ep-g{i}','glass',name,EP+'WindowGlassMaterials.idf',
             'Усреднённые параметры стекла или плёнки при нормальном падении. '
             'Передняя поверхность обращена наружу. Rev обозначает разворот покрытия.',[sheet],**params)
    for _,name,gas,thick in idf('WindowGasMaterials.idf'):
        sheets[name]=dict(kind='gas',name=name,gas=gas,thickness_mm=round(float(thick)*1000,6))
    props=re.findall(r'^!\s*U\s*=\s*([\d.]+)\s+SHGC\s*=\s*([\d.]+)\s+TSOL\s*=\s*([\d.]+)\s+TVIS\s*=\s*([\d.]+)',
                     get('WindowConstructs.idf'),flags=re.M)
    constructs=list(idf('WindowConstructs.idf'))
    assert len(constructs)==len(props)==207
    for i,((_,name,*names),data) in enumerate(zip(constructs,props),1):
        layers=[sheets[v] for v in names]
        u_value,shgc,solar_t,visible_t=map(float,data)
        info=dict(u_value=u_value,shgc=shgc,solar_t=solar_t,visible_t=visible_t)
        for band in ['solar','visible']:
            tr=(1.,0.,0.)
            for sheet in layers:
                if sheet['kind']=='glass':
                    tr=combine(tr,[sheet[band+s] for s in ('_t','_r','_rb')])
            info[band+'_r']=round(tr[1],6)
            info[band+'_rb']=round(tr[2],6)
        save(db,f'ep-u{i}','unit',name,EP+'WindowConstructs.idf',
             'U по центру остекления, SHGC и T взяты из справочника. R оценено по средним параметрам '
             'отдельных стёкол с учётом многократных отражений. Порядок слоёв от улицы к помещению.',
             layers,**info)
    data={line.split()[0]:float(line.split()[1]) for line in get('Window5DataFile.dat').splitlines()
          if line.startswith(('Tsol ','Tvis ','Rfsol ','Rbsol ','Rfvis ','Rbvis '))}
    glass=dict(kind='glass',name='CLR-3.CIG',thickness_mm=2.97)
    save(db,'ep-w5','window','DoubleClear · Horizontal Slider',EP+'Window5DataFile.dat',
         'Окно с горизонтальными раздвижными створками. Характеристики по центру остекления, '
         'нормальное падение.',[glass,dict(kind='gas',name='Air',thickness_mm=12.7),glass],
         u_value=2.764,shgc=.774,solar_t=data['Tsol'],solar_r=data['Rfsol'],solar_rb=data['Rbsol'],
         visible_t=data['Tvis'],visible_r=data['Rfvis'],visible_rb=data['Rbvis'])


def windows(db):
    for r in csv.DictReader(get('materials_glazing.csv').splitlines()):
        num=r['materials_glazing_id']
        kind=r['fenestration_type']
        category={'FixedWindow':'Глухое окно','OperableWindow':'Открывающееся окно',
                  'GlazedDoor':'Остеклённая дверь','GlassSkylightwithCurb':'Зенитный фонарь',
                  'PlasticSkylightwithCurb':'Зенитный фонарь'}[kind]
        if r['material_type']=='Solarfilms':
            category='Солнцезащитная плёнка'
            desc='Без стекла.'
        else:
            desc=' · '.join([kind,r['fenestration_number_of_panes'],r['fenestration_frame_type'],
                             r['fenestration_gas_fill'],r['fenestration_tint']])
            if r['fenestration_low_emissivity_coating']=='True':
                desc+=' · Low-E'
        save(db,'btap-'+num,'window',f'{category} · BTAP {num}',BTAP,
             f"{r['description']}. {desc} Данные OpenStudio(R) BTAP. SHGC учитывает вторичное теплопоступление.",
             [],u_value=float(r['U_W_per_m2-K']) if r['U_W_per_m2-K'] else None,
             shgc=float(r['solar_heat_gain_coefficient']),visible_t=float(r['visible_transmittance']))


def ref_spectra(db):
    samples={}
    for file in ('CLEAR_3.DAT','CLEAR_6.DAT','CLEAR5.LOF','LOW-E_5.LOF','CSR42_3.afg','SS20-8_3ww.bsf'):
        def param(key):
            return re.search(r'\{ '+key+r': (.*?) \}',get(file)).group(1).strip()
        id_=param('NFRC ID')
        title='NFRC '+id_+' · '+param('Product Name')
        thick=float(re.search(r'\{ Thickness \} ([\d.]+)',get(file)).group(1))
        sheet=dict(kind='glass',id='gl:nfrc-'+id_,name=title,thickness_mm=thick,
                   coating=param('Coated Side'))
        spec=list(numbers(file))
        save(db,'nfrc-'+id_,'spectral',title,PYWC+file,
             param('Manufacturer')+' · '+param('Type')+'. Спектр из примеров pyWinCalc. '+ 
             'T, R передней и задней поверхностей остекления.',[sheet],spec)
        samples[id_]=sheet,spec
    for id_,body in re.findall(r'NFRC_(\w+)\(\)(.*?)\n    \}',get('spectralSampleData.cpp'),re.S):
        if id_ in samples:
            continue
        spec=[]
        for w,vals,diffuse in re.findall(r'\{\s*([\d.]+),\s*\{([^{}]*)\}\s*,\s*\{([^{}]*)\}',body):
            t,tb,f,b=map(float,vals.split(','))
            assert t==tb and not any(map(float,diffuse.split(',')))
            spec.append([float(w),t,f,b])
        title='NFRC '+id_
        sheet=dict(kind='sample',id='gl:nfrc-'+id_,name=title,thickness_mm=None)
        if max(r[1] for r in spec)==0:
            title+=' · Непрозрачный образец'
        save(db,'nfrc-'+id_,'spectral',title,WCE,'Спектр из примеров WINDOW Calc Engine. '
             'Толщина образца в таблице не указана.',[sheet],spec)
        samples[id_]=sheet,spec
    assert len(samples)==17
    return samples


def modeled(db,samples):
    # Six complete product files. Coatings face the cavity, not weather or the room.
    gap=dict(kind='gas',name='Воздух 12 мм',thickness_mm=12.0)
    products=[key for key,(sheet,_) in samples.items() if sheet.get('thickness_mm')]
    assert len(products)==6
    for outer in products:
        for inner in products:
            for middle in (None,'102','103','9803'):
                seq=[outer]+([middle] if middle else [])+[inner]
                parts=[]
                codes=[]
                for idx,key in enumerate(seq):
                    sheet,rows=samples[key]
                    flip=(idx==0 and sheet['coating']=='Front' or
                          idx==len(seq)-1 and sheet['coating']=='Back')
                    if flip:
                        sheet={**sheet,'name':sheet['name']+' (разворот)','reversed':True}
                        rows=[[w,t,b,f] for w,t,f,b in rows]
                    parts.append((sheet,rows))
                    codes.append(key+('⁎' if flip else ''))
                lo=max(q[0][0] for p,q in parts)
                hi=min(2.5,min(q[-1][0] for p,q in parts))
                grid=sorted({row[0] for p,q in parts for row in q if lo<=row[0]<=hi})
                result=[]
                for w in grid:
                    tr=(1.,0.,0.)
                    for _,q in parts:
                        tr=combine(tr,sample(q,w))
                    result.append([w]+[round(x,9) for x in tr])
                layers=[parts[0][0]]
                for p,q in parts[1:]:
                    layers.extend([gap,p])
                name=('Двухкамерный' if middle else 'Однокамерный')+' · NFRC '+' / '.join(codes)
                save(db,'stack-'+'-'.join(seq),'model',name,
                     'Расчёт по записям '+', '.join(p['id'] for p,q in parts),
                     'Модельный стеклопакет. Нормальное падение, некогерентное сложение интенсивностей '
                     'с многократными отражениями. Потери в зазорах отсутствуют. Покрытия обращены в камеру. '
                     'Знак ⁎ указывает разворот образца. Условия монтажа изготовитель не подтверждал.',
                     layers,result)


if __name__=='__main__':
    with zipfile.ZipFile(HERE/'inputs.zip') as archive:
        INPUT={f:archive.read(f).decode('cp1252') for f in archive.namelist()}
    WEIGHTS=spectrum_weights()
    dest=HERE.parent/'data'/'glass.sqlite'
    dest.parent.mkdir(exist_ok=True)
    tmp=dest.with_suffix('.tmp')
    if tmp.exists():
        tmp.unlink()
    con=sqlite3.connect(tmp)
    try:
        con.execute('CREATE TABLE glazing(id TEXT PRIMARY KEY, shelf TEXT, keywords TEXT, summary TEXT, extra TEXT)')
        energyplus(con)
        windows(con)
        samples=ref_spectra(con)
        modeled(con,samples)
        print(con.execute('SELECT shelf,COUNT(*) FROM glazing GROUP BY shelf').fetchall())
        con.commit()
    finally:
        con.close()
    tmp.replace(dest)
