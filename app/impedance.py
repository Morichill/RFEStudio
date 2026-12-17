"""Small-signal leaky dielectric layers. SI throughout the circuit."""
import math,cmath

def scalar(v,name,lo=0,hi=1e20):
    if type(v) not in (float,int) or not math.isfinite(v) or not lo<=v<=hi:
        raise ValueError(f'Проверьте «{name}», допустимо {lo:g}…{hi:g}.')
    return v

def run(d):
    layers=d['layers']
    if not 1<=len(layers)<=100: raise ValueError('Укажите от 1 до 100 слоёв')
    direction=d.get('direction')
    if direction not in ('across','along'): raise ValueError('Укажите направление тока')
    length=scalar(d['length'],'Длина',1e-8,1e6)*.001
    width=scalar(d['width'],'Ширина',1e-8,1e6)*.001
    rc=scalar(d['contacts'],'Сопротивление контактов')
    f0=scalar(d['start'],'Начальная частота',1.e-6,1.e10)
    f1=scalar(d['end'],'Конечная частота',f0,1.e10)
    n=scalar(d['count'],'Число точек',1,5001)
    if n!=int(n):raise ValueError('Число точек должно быть целым')
    n=int(n) if f1>f0 else 1
    if n==1:f1=f0
    notes=[]
    if f1>1e6:notes.append('На высоких частотах проверьте дисперсию, индуктивность и применимость сосредоточенной модели.')
    def branch(a,j):
        key='Слой '+str(j+1)
        if a.get('shape','film')!='film':raise ValueError('Для электрической схемы нужны сплошные плоские слои.')
        t=scalar(a['thickness'],key+' · толщина',1.e-4)*1.e-9
        s=a.get('sigma')
        ep=a.get('eps_r')
        if s is None:
            if not d.get('insulator'):raise ValueError(key+' · отсутствует σ. Назначьте свойство или явно примите σ = 0.')
            s=0
            notes.append(key+' · принято σ = 0.')
        if ep is None:
            if s and a.get('kind')=='metal':
                ep=1
                notes.append(key+' · для металла принято εᵣ = 1, дисперсия не учитывается.')
            else:raise ValueError(key+' · отсутствует εᵣ. Добавьте параметр в библиотеке.')
        g=scalar(s,key+' · σ') 
        perm=scalar(ep,key+' · εᵣ',1.e-12)*8.8541878128e-12
        geom=width*length/t if direction=='across' else width*t/length
        return g*geom,perm*geom
    gc=[branch(a,j) for j,a in enumerate(layers)]
    if direction=='across':
        r=sum(1/g for g,c in gc) if all(g for g,c in gc) else None
        cseries=1/sum(1/c for g,c in gc)
    else:
        g=sum(g for g,c in gc)
        r=1/g if g else None
        cseries=sum(c for g,c in gc)
    rows=[]
    for j in range(n):
        f=f0*(f1/f0)**(j/max(1,n-1));w=2*math.pi*f
        ys=[complex(g,c*w) for g,c in gc]
        z=rc+(sum(1/y for y in ys) if direction=='across' else 1/sum(ys))
        rows.append([f,z.real,z.imag,abs(z),math.degrees(cmath.phase(z)),(1/z).imag/w])
    return dict(rows=rows,warnings=notes,Rdc=None if r is None else rc+r,Cgeom=cseries,
                branches=[dict(G=g,C=c) for g,c in gc])

