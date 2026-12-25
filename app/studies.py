"""Asynchronous optical experiments. Each worker owns a fresh Meep process."""
import json
import os
import sys
import time
import traceback
from pathlib import Path
from importlib import import_module

import solver

LASER_STUDIES = {'convergence': 'Сходимость карты', 'processing': 'Лазерная обработка',
                 'ttm': 'Электроны и решётка · TMM', 'photons': 'Перенос фотонов', 'pulse_train': 'Серия импульсов'}
LABELS = {**LASER_STUDIES, 'volume':'Объёмная сцена · серия','adaptive': 'Локальная сетка МКЭ', 'nearfield': 'Сечение поля', 'design': 'Оптимизация', 'refine': 'Сходимость сетки',
          'rf_network':'Радиочастотный спектр'}


def envelope(kind, project, options):
    """Bound the *whole* run before launch, without materialising DFT arrays."""
    if kind not in LABELS or not isinstance(options, dict):
        raise ValueError('Неизвестный тип исследования или параметры.')
    mod = import_module(kind)
    if kind == 'nearfield':
        if len(project['wavelengths']) != 1:
            raise ValueError('Выберите одну длину волны для сечения.')
        pixels = mod.pixel_bound(project, options)
        if pixels > mod.MAX_PIXELS:
            raise ValueError(f'В сечении более {mod.MAX_PIXELS} узлов. Увеличьте шаг сетки.')
        return {**project, 'mode': 'meep'}, pixels
    return mod.estimate(project, options), 0


def run(kind, spec, options, report):
    if kind not in LABELS:
        raise ValueError('Неизвестный тип исследования.')
    if kind in ('processing', 'convergence','rf_network') or (kind=='volume' and options.get('lab',{}).get('kind')=='rcwa'):
        return import_module(kind).solve(spec, options, report)
    if kind == 'ttm':
        import deposition
        return deposition.coherent(spec, options, report)
    if kind == 'photons':
        import photons
        return photons.solve(spec, options, report)
    if kind == 'pulse_train':
        import laser
        return laser.run(spec, pulses=options['pulses'], report=report)
    if kind == 'adaptive': spec['mode']='tmm'
    if kind in ('nearfield','refine'):
        spec['mode'] = 'meep'
    if spec['mode'] == 'meep' and any(l.get('incoherent') for l in spec['layers']):
        raise ValueError('Для расчёта Meep отключите усреднение фазы в каждом слое.')
    if kind == 'nearfield':
        notes = solver.validate(spec)
    else:
        notes = []
    result = import_module(kind).solve(spec, options, report)
    result['warnings'] = list(dict.fromkeys(notes + result.get('warnings', [])))
    return result


def write(target, data):
    tmp = target.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, default=lambda v:v.tolist())
    # A concurrent Windows poll may still hold the previous result open.
    for attempt in range(10):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.04)


def worker():
    previous = -1.
    out = Path('output.json')
    def report(percent, stage, partial=None):
        nonlocal previous
        now = time.monotonic()
        if now - previous >= .24 or partial is not None:
            previous = now
            write(out, dict(progress=max(0.,min(1.,float(percent)/100)), stage=str(stage),
                            done=False, partial=partial))
    try:
        job = json.loads(Path('input.json').read_text('utf8'))
        report(0, 'Загрузка расчётного модуля')
        result = run(job['kind'], job['spec'], job['options'], report)
        write(out, dict(done=True, progress=1, stage='Готово', value=result))
    except Exception as exc:
        traceback.print_exc()
        write(out, dict(done=True, error=str(exc) or type(exc).__name__))


if __name__ == '__main__':
    worker()

