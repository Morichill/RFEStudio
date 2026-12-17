"""Global, convergence-driven refinement of a uniform CPU Meep grid."""
from __future__ import annotations

import math
import time
import solver

KEYS = ('R', 'T', 'A')
MAX_WAVELENGTHS = {False: 31, True: 9}


def _settings(spec, options):
    if not isinstance(options, dict) or set(options)-{'start','factor','tol','levels','stable'}:
        raise ValueError('Неизвестный параметр сгущения сетки.')

    def value(key, label, default, lo, hi, integer=False):
        x = options.get(key, default)
        if type(x) not in (int,float) or not lo <= x <= hi:
            raise ValueError(f'{label} · допустимо от {lo:g} до {hi:g}.')
        if integer and int(x) != x:
            raise ValueError(f'{label} · укажите целое число.')
        return int(x) if integer else x

    levels = value('levels','Число сеток',4,2,6,True)
    return dict(levels=levels,
                stable=value('stable','Число подтверждений',min(2,levels-1),1,min(2,levels-1),True),
                start=value('start','Начальный шаг, нм',spec.get('dx'),.001,1e5),
                factor=value('factor','Коэффициент сгущения',1.5,1.15,2),
                tol=value('tol','Абсолютный допуск',.005,1e-6,.1))


def _plan(spec,options):
    if not isinstance(spec,dict) or spec.get('mode','meep') not in ('meep','tmm'):
        raise ValueError('Нужен проект Meep или TMM.')
    layers = spec.get('layers')
    if not isinstance(layers,list) or not 1<=len(layers)<=100 or not all(isinstance(s,dict) for s in layers):
        raise ValueError('Задайте от 1 до 100 слоёв.')
    periodic = solver._periodic(spec)
    ws = spec.get('wavelengths')
    limit = MAX_WAVELENGTHS[periodic]
    if not isinstance(ws,list) or not 1<=len(ws)<=limit:
        raise ValueError(f'На одну серию допустимо от 1 до {limit} длин волн.')
    for w in ws:
        solver._number(w,'Длина волны')
    if any(b<=a for a,b in zip(ws,ws[1:])):
        raise ValueError('Длины волн должны строго возрастать.')
    p = _settings(spec,options)
    bounds = [p['start']]
    for key in ('r','t','pad','pml'):
        bounds.append(solver._number(spec.get(key),key)/(4 if key=='pml' else 2))
    if periodic:
        periods = [solver._number(spec.get(k),k) for k in ('px','py')]
        if not all(.004<=n<=1e8 for n in periods):
            raise ValueError('Проверьте периоды решётки.')
        bounds.append(min(periods)/4)
        # Exact integer GCD on a 10^-6 nm scale. Confirm the original ratios
        # at every level, including the finest, against Meep's tolerance.
        pitch = math.gcd(*(round(x*1e6) for x in periods))/1e6
    features = []
    for i,layer in enumerate(layers,1):
        if layer.get('incoherent'):
            raise ValueError('Meep требует когерентных слоёв. Отключите усреднение фазы в модели.')
        shape=layer.get('shape','film')
        if shape not in solver.SHAPES:
            raise ValueError(f'Слой {i} · неизвестная форма.')
        h=solver._number(layer.get('thickness'),f'Слой {i}, толщина')
        features.append((h,i,'Z'))
        if shape!='film':
            x=solver._number(layer.get('x'),f'Слой {i}, размер X')
            y=solver._number(layer.get('y'),f'Слой {i}, размер Y') if shape=='ellipse' else x
            w,b=solver._footprint(layer)
            if (abs(layer.get('cx',0))+w/2>periods[0]/2+1e-8 or
                    abs(layer.get('cy',0))+b/2>periods[1]/2+1e-8):
                raise ValueError(f'Слой {i} · островок выходит за период. Проверьте угол и смещение.')
            if shape=='sphere' and not math.isclose(h,x,rel_tol=1e-7):
                raise ValueError(f'Слой {i} · диаметр шара должен быть равен толщине.')
            features.extend([(x,i,'X'),(y,i,'Y')])
    size,layer,axis = min(features)
    upper = min(size,*bounds)
    steps=[]
    for _ in range(p['levels']):
        if upper<.001:
            raise ValueError('Шаг меньше 0,001 нм. Сократите число сеток или коэффициент сгущения.')
        if periodic:
            dx = pitch/max(1,math.ceil(pitch/upper-1e-10))
            if dx>upper:
                dx = pitch/(round(pitch/dx)+1)
            if dx<.001 or any(abs(x/dx-round(x/dx))>1e-6 for x in periods):
                raise ValueError('Нет подходящего общего шага ≥ 0,001 нм. Проверьте периоды X и Y.')
        else:
            dx=upper
        steps.append(dx)
        upper=dx/p['factor']
    return p,steps,dict(size=size,layer=layer,axis=axis,periodic=periodic)


def estimate(spec,options):
    """Return a new job at the smallest allowed step, even before nk lookup."""
    _,steps,_=_plan(spec,options)
    return dict(spec,mode='meep',dx=steps[-1])


def _grid(spec):
    step=spec['dx']
    xy=[round(spec[k]/step) for k in ('px','py')] if solver._periodic(spec) else [1,1]
    return xy+[solver._cells_z(spec)]


def _difference(prev,rows):
    if len(prev)!=len(rows) or not rows:
        raise ValueError('В спектрах разное число отсчётов.')
    delta={k:0. for k in KEYS}
    maximum=-1
    for a,b in zip(prev,rows):
        if a['wavelength']!=b['wavelength']:
            raise ValueError('Для сравнения нужны одинаковые длины волн.')
        for key in KEYS:
            value=abs(b[key]-a[key])
            if not math.isfinite(value):
                raise ArithmeticError('Спектр содержит неконечные значения.')
            delta[key]=max(delta[key],value)
            if value>maximum:
                maximum,channel,wavelength=value,key,b['wavelength']
    return dict(delta=maximum,channels=delta,worst=channel,wavelength=wavelength)


def _meep():
    try:
        import meep as mp
        if not hasattr(mp,'Simulation'):
            raise ImportError('meep.Simulation')
        mp.verbosity(0)
        return mp
    except (ImportError,AttributeError,OSError) as exc:
        raise RuntimeError(f'Не удалось загрузить PyMeep. Проверьте вычислительную среду. {exc}') from exc


def solve(spec,options,report):
    p,plan,geometry=_plan(spec,options)
    final=dict(spec,mode='meep',dx=plan[-1])
    if math.prod(_grid(final))>10_000_000 or solver._depth(final)/final['dx']>150000:
        raise ValueError('Последняя сетка превышает предел Meep. Сократите число сеток или коэффициент сгущения.')
    solver.validate(dict(final,dx=plan[0]))
    ws=spec['wavelengths']
    n=len(ws)
    min_wave=min([min(ws)]+[w/math.hypot(*pair) for layer in spec['layers']
                             for w,pair in zip(ws,layer['nk'])])
    geometry['wave']=min_wave
    report(0,'Подготовка серии Meep')
    mp=_meep()
    levels=[]
    stable=0
    start=time.monotonic()
    notes=[]
    if plan[0] < p['start']*(1-1e-9):
        notes.append(f"Начальный шаг уменьшен до {plan[0]:.7g} нм с учётом размеров, отступов и периодов.")
    for j,dx in enumerate(plan):
        job=dict(spec,dx=dx,mode='meep')
        warnings=solver.validate(job)
        grid=_grid(job)
        rows=[]
        clock=time.monotonic()
        tick=-math.inf
        def update(i,phase,fraction):
            nonlocal tick
            now=time.monotonic()
            if fraction and now-tick<.2:
                return
            tick=now
            progress=(j+(i+(phase+fraction)/2)/n)*100/len(plan)
            title='Образец' if phase else 'Воздух'
            report(progress,f'Сетка {j+1}/{len(plan)} · {dx:.6g} нм · {title} · λ {ws[i]:g} нм')
        for i,w in enumerate(ws):
            row,extra=solver._point(mp,job,i,update)
            if row.get('wavelength')!=w or not all(math.isfinite(row[k]) for k in KEYS):
                raise ArithmeticError('Нет корректного спектра для сравнения сеток.')
            rows.append(row)
            warnings.extend(extra)
        physical=all(-.002<=row[key]<=1.002 for row in rows for key in KEYS)
        if not physical:
            warnings.append('Потоки вне допустимых границ. Этот уровень не засчитывается.')
        change=(_difference(levels[-1]['rows'],rows) if j else
                dict(delta=None,channels=None,worst=None,wavelength=None))
        stable=(stable+1 if j and physical and levels[-1]['physical'] and
                change['delta']<=p['tol'] else 0)
        levels.append(dict(index=j+1,dx=dx,grid=grid,cells=math.prod(grid),rows=rows,
                           seconds=time.monotonic()-clock,featureCells=geometry['size']/dx,
                           waveCells=min_wave/dx,physical=physical,stable=stable,
                           warnings=list(dict.fromkeys(warnings)),**change))
        converged=stable>=p['stable']
        done=converged or j==len(plan)-1
        status=('Допуск достигнут' if converged else
                'Не сошлось · достигнут предел сеток' if done else
                f'Рассчитано сеток {j+1} из {len(plan)}')
        result=dict(done=done,converged=converged,status=status,dx=dx,rows=rows,
                    geometry=geometry,plan=plan,options=p,levels=levels.copy(),
                    stable=stable,seconds=time.monotonic()-start,
                    warnings=list(dict.fromkeys(notes+warnings)),**change)
        report(100 if done else 100*(j+1)/len(plan),status,result)
        if done:
            return result
