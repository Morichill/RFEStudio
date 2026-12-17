"""Bounded derivative-free design of current TMM and serial Meep stacks.

All widths in nm. Each uncached spectrum counts once, including the reference.
The solver never mutates its inputs or material tables. See docs/Design.md.
"""
import math
import time

import optics
import solver


_LIMITS = {'tmm': (12, 600, 501), 'meep': (6, 32, 9)}
_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _number(x, lo, hi, label, integer=False):
    if (type(x) not in (int, float) or not lo <= x <= hi
            or integer and int(x) != x):
        extra = 'целое число ' if integer else ''
        raise ValueError(f'{label} — нужно {extra}от {lo:g} до {hi:g}.')
    return int(x) if integer else float(x)


def _settings(spec, options):
    if not isinstance(spec, dict) or not isinstance(options, dict):
        raise ValueError('Нужны параметры проекта и оптимизации.')
    mode = spec.get('mode')
    if mode not in ('tmm', 'meep'):
        raise ValueError('Выберите TMM или Meep.')
    fdtd = mode == 'meep'
    layers, wavelengths = spec.get('layers'), spec.get('wavelengths')
    nvar, nmax, nwl = _LIMITS[mode]
    if not isinstance(layers, list) or not 1 <= len(layers) <= 100:
        raise ValueError('Поддерживается от 1 до 100 слоёв.')
    if not isinstance(wavelengths, list) or not 1 <= len(wavelengths) <= nwl:
        raise ValueError(f'Число длин волн для {mode.upper()} от 1 до {nwl}.')
    for i, w in enumerate(wavelengths):
        _number(w, 1e-10, 1e10, 'Длина волны, нм')
        if i and wavelengths[i-1] >= w:
            raise ValueError('Длины волн должны строго возрастать.')
    budget = _number(options.get('budget'), 2, nmax, 'Число оценок', True)
    work = budget*len(wavelengths)
    if fdtd and work > 128:
        raise ValueError('Для Meep число оценок × число длин волн не должно превышать 128.')
    if not fdtd and work*len(layers) > 6_000_000:
        raise ValueError('Для TMM число оценок × число длин волн × число слоёв не должно превышать 6 млн.')
    metric = options.get('metric', 'T')
    goal = options.get('goal', 'max')
    aggregate = options.get('aggregate', 'mean')
    if metric not in ('R', 'T', 'A') or goal not in ('max', 'min', 'match') or aggregate not in ('mean', 'worst'):
        raise ValueError('Проверьте цель и способ оценки спектра.')
    target = _number(options.get('target'), 0, 1, 'Целевое значение') if goal == 'match' else None
    dx = _number(spec.get('dx'), 1e-10, 1e10, 'Шаг сетки') if fdtd else 0
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict) or layer.get('shape') not in solver.SHAPES:
            raise ValueError(f'Проверьте форму слоя №{i+1}.')
        if not fdtd and layer['shape'] != 'film':
            raise ValueError('Для островков выберите Meep в редакторе.')
        if fdtd and layer.get('incoherent'):
            raise ValueError('Для Meep отключите усреднение фазы в редакторе.')
        _number(layer.get('thickness'), max(dx, 1e-10), 1e10, f'Толщина слоя №{i+1}')
    raw = options.get('variables')
    if not isinstance(raw, list) or not 1 <= len(raw) <= nvar:
        raise ValueError(f'Для {mode.upper()} выберите от 1 до {nvar} переменных.')
    variables, seen = [], set()
    for v in raw:
        if not isinstance(v, dict):
            raise ValueError('Проверьте описание переменной.')
        j = _number(v.get('layer'), 0, len(layers)-1, 'Индекс слоя', True)
        layer = layers[j]
        shape, field = layer['shape'], v.get('field')
        label = f'Слой №{j+1}'
        if field == 'thickness' and shape == 'sphere':
            field = 'x'
        if field not in ('thickness', 'x', 'y') or (field == 'y' and shape != 'ellipse') or (
                field == 'x' and shape == 'film'):
            raise ValueError(f'{label} — параметр не определяет геометрию этой фигуры.')
        if (j, field) in seen:
            raise ValueError(f'{label} — переменная указана дважды.')
        seen.add((j, field))
        upper = 1e10
        lo = _number(v.get('lo'), max(dx, 1e-10), upper, f'{label}, нижняя граница, нм')
        hi = _number(v.get('hi'), max(dx, 1e-10), upper, f'{label}, верхняя граница, нм')
        if lo >= hi:
            raise ValueError(f'{label} — нижняя граница должна быть меньше верхней.')
        start = _number(layer.get(field), lo, hi, f'{label}, исходный размер в пределах поиска, нм')
        variables.append(dict(layer=j, field=field, lo=lo, hi=hi, start=start))
    if fdtd and solver._periodic(spec):
        px = _number(spec.get('px'), dx, 1e10, 'Период X')
        py = _number(spec.get('py'), dx, 1e10, 'Период Y')
        # At fixed orientation and centre the bounding box is monotone in
        # both local widths, including when a rotated major axis exceeds px.
        largest = _candidate(spec, variables, [v['hi'] for v in variables])
        for i, layer in enumerate(largest['layers']):
            if layer['shape'] == 'film':
                continue
            _number(layer.get('x'), dx, 1e10, 'Размер X')
            if layer['shape'] == 'ellipse':
                _number(layer.get('y'), dx, 1e10, 'Размер Y')
            w, h = solver._footprint(layer)
            if (abs(layer.get('cx',0))+w/2 > px/2+1e-8 or
                    abs(layer.get('cy',0))+h/2 > py/2+1e-8):
                raise ValueError(f'Слой №{i+1} на верхних границах выходит за период. Уменьшите ширину с учётом центра и поворота.')
    return dict(metric=metric, goal=goal, target=target, aggregate=aggregate,
                budget=budget, variables=variables)


def _candidate(spec, variables, values):
    layers = [layer.copy() for layer in spec['layers']]
    for variable, value in zip(variables, values):
        layer = layers[variable['layer']]
        layer[variable['field']] = value
        if layer['shape'] == 'sphere':
            layer['thickness'] = layer['x']
    return dict(spec, layers=layers)


def estimate(spec, options):
    """Largest simulation domain over all feasible widths, before n,k lookup."""
    variables = _settings(spec, options)['variables']
    return _candidate(spec, variables, [v['hi'] for v in variables])


def _quality(rows, settings):
    values = [r[settings['metric']] for r in rows]
    worst = settings['aggregate'] == 'worst'
    goal = settings['goal']
    if goal == 'match':
        errors = [abs(v-settings['target']) for v in values]
        return max(errors) if worst else math.sqrt(math.fsum(e*e for e in errors)/len(errors))
    if worst:
        return min(values) if goal == 'max' else max(values)
    return math.fsum(values)/len(values)


def _radical(index, base):
    value, scale = 0., 1.
    while index:
        index, digit = divmod(index, base)
        scale /= base
        value += digit*scale
    return value


def _search(variables, budget, dx, evaluate):
    """Halton exploration, then bounded coordinate polling and pattern moves."""
    start = tuple(v['start'] for v in variables)
    lo, hi = ([v[k] for v in variables] for k in ('lo', 'hi'))
    n = len(start)
    ranges = [b-a for a, b in zip(lo, hi)]
    # Retain exact starting values and endpoints. For Meep, lattice steps
    # are anchored on the supplied geometry instead of moving the reference.
    def project(i, value):
        if value <= lo[i]:
            return lo[i]
        if value >= hi[i]:
            return hi[i]
        if dx:
            value = start[i] + dx*round((value-start[i])/dx)
        if abs(value-start[i]) <= 1e-13*ranges[i]:
            return start[i]
        return min(hi[i], max(lo[i], float(f'{value:.13g}')))

    cache = {}
    best = start
    def trial(values):
        nonlocal best
        if len(cache) >= budget:
            return
        point = tuple(project(i, value) for i, value in enumerate(values))
        if point not in cache:
            cache[point] = evaluate(point)
            if cache[point] < cache[best]:
                best = point

    trial(start)
    # Reserve most of the budget for exploitation. One point at the centre
    # plus deterministic low-discrepancy designs for inexpensive broad scans.
    probes = min(40, budget//6) if not dx else (1 if budget >= 8 else 0)
    for k in range(probes):
        trial([a+width*(.5 if k == 0 else _radical(k, _PRIMES[i]))
               for i, (a, width) in enumerate(zip(lo, ranges))])
    step = .25
    direction = [1 if start[i] <= (lo[i]+hi[i])*.5 else -1 for i in range(n)]
    while len(cache) < budget:
        anchor = best
        for i in range(n):
            if len(cache) >= budget:
                break
            centre = best
            shift = max(dx, step*ranges[i])
            if dx:
                shift = max(1, round(shift/dx))*dx
            for sign in (direction[i], -direction[i]):
                point = list(centre)
                point[i] += sign*shift
                trial(point)
                if best != centre:
                    direction[i] = sign
                    break
        if best != anchor:
            # Extrapolate the entire successful sweep, then re-poll there.
            trial([2*v-u for u, v in zip(anchor, best)])
        else:
            if dx and step*max(ranges) <= dx:
                return 'grid'
            if not dx and step < 1e-5:
                return 'tolerance'
            step *= .5
    return 'budget'


def solve(spec, options, report):
    settings = _settings(spec, options)
    variables, budget = settings['variables'], settings['budget']
    fdtd = spec['mode'] == 'meep'
    dx = spec['dx'] if fdtd else 0
    waves = spec['wavelengths']
    if fdtd:
        solver.validate(spec)
        solver.validate(estimate(spec, options))
    if settings['metric'] == 'A' and all(k == 0 for l in spec['layers'] for _, k in l['nk']):
        raise ValueError('У всех слоёв k = 0 на выбранных длинах волн. Поглощение равно нулю. Выберите R или T.')
    report(0, 'Проверка исходной структуры', None)
    if fdtd:
        import meep as mp
        mp.verbosity(0)
    history, initial, best = [], None, None
    rejected, last = 0, -math.inf
    larger = settings['goal'] == 'max'

    def notify(percent, stage, force=False):
        nonlocal last
        now = time.monotonic()
        if force or now-last >= .25:
            last = now
            partial = None if not best else dict(evaluations=len(history), score=best['score'],
                values=best['values'], series=[[r['index'], r['score'], r['running']] for r in history])
            report(percent, stage, partial)

    def evaluate(point):
        nonlocal initial, best, rejected
        candidate = _candidate(spec, variables, point)
        index = len(history)+1
        stage = f'Вариант {index} из {budget}'
        if fdtd:
            notes = solver.validate(candidate)
            rows = []
            def progress(i, phase, fraction):
                part = (i+(phase+fraction)*.5)/len(waves)
                label = 'опора' if phase == 0 else 'образец'
                notify(100*(index-1+part)/budget, f'{stage} · {waves[i]:g} нм · {label}')
            for i in range(len(waves)):
                row, warnings = solver._point(mp, candidate, i, progress)
                rows.append(row)
                notes.extend(warnings)
        else:
            result = optics.tmm(candidate, [])
            rows, notes = result['rows'], result['warnings']
        tol = .002 if fdtd else 1e-6
        valid = all(-tol <= r[key] <= 1+tol for r in rows for key in ('R','T','A'))
        score = _quality(rows, settings) if valid else None
        if not valid:
            if not best:
                raise ValueError('Исходные мощности вне физических границ. Проверьте сетку, PML, затухание и параметры слоёв.')
            rejected += 1
        elif best is None or (score > best['score'] if larger else score < best['score']):
            best = dict(index=index, score=score, values=list(point), rows=rows,
                        warnings=list(dict.fromkeys(notes)))
            if initial is None:
                initial = best
        history.append(dict(index=index, score=score, values=list(point), running=best['score']))
        notify(100*index/budget, stage, index == 1)
        return math.inf if score is None else (-score if larger else score)

    reason = _search(variables, budget, dx, evaluate)
    warnings = list(dict.fromkeys(initial['warnings']+best['warnings']))
    if rejected:
        warnings.append(f'Исключено вариантов из-за нефизических значений R, T, A — {rejected}.')
    if fdtd:
        warnings.append('Проверьте лучший вариант в Meep на более мелкой сетке и при большем времени затухания.')
    if any(v['lo'] == x or v['hi'] == x for v,x in zip(variables,best['values'])):
        warnings.append('Лучшее значение достигло границы поиска. Если допустимо, расширьте диапазон и повторите расчёт.')
    if len(history) < len(variables)+1:
        warnings.append('Слишком мало вариантов для независимой проверки всех переменных.')
    notify(100, 'Поиск завершён', True)
    return dict(mode=spec['mode'], options=settings, initial=initial, best=best,
                evaluations=len(history), rejected=rejected, history=history, reason=reason,
                warnings=warnings)
