"""Reproduce the synthetic mesh comparison with the packaged Python runtime."""
from pathlib import Path
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import deposition
import photons


def benchmark(method, mesh):
    metal = method == 'tmm'
    layer = dict(name="Synthetic", shape="film", thickness=60 if metal else 6000,
                 nk=[[.4, 3.]] if metal else [[1., .01]])
    spec = dict(wavelengths=[600], layers=[layer])
    config = dict(wavelength=600, mode='energy', power=.001, duration=.001, cool=.02,
                  radius=10, profile='gaussian', temporal='gaussian', ambient=300,
                  rear='fixed' if metal else 'insulated', mesh=mesh)
    options = dict(laser=config, mapRadius=3, thermal='two',
                   ttm=[dict(ce=3e4, cl=2e6, ke=30, kl=2, g=3e16)])
    if not metal:
        options.update(histories=100000, generator='sha256', seed='ab'*48,
                       medium=[dict(mus=100, g=.75)])
    solver = deposition.coherent if metal else photons.solve
    result = solver(spec, options, lambda *_: None)
    heat, grid = result['heat'], result['map']
    if heat['energy_error'] > 1e-6 or not math.isclose(
            grid['inside_uJ'] + grid['outside_uJ'], config['power']*result['A'], rel_tol=1e-9):
        raise ArithmeticError('Energy check failed')
    return dict(description='Synthetic mesh comparison, no material assignment',
                spec=spec, options=options, result=result)


if __name__ == '__main__':
    destination = Path(__file__).resolve().parents[1]/'out'/'mesh-comparison'
    destination.mkdir(exist_ok=True, parents=True)
    print('source mesh A Te_max_K Tl_max_K lag_ps energy_error')
    for method in ('mc', 'tmm'):
        for mesh in (1, 2):
            record = benchmark(method, mesh)
            result = record['result']
            heat = result['heat']
            print(method, mesh, result['A'], heat['electron_peak_K'], heat['lattice_peak_K'],
                  heat['lag_ns']*1000, heat['energy_error'], flush=True)
            (destination/f'{method}-{mesh}.json').write_text(
                json.dumps(record, allow_nan=False, ensure_ascii=False), encoding='utf8')
