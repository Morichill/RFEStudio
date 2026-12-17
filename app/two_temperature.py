"""Diffusive two-temperature model with local electron/lattice exchange (SI)."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from laser import _num

MAX_CELLS = 8192


def parameters(options, ids):
    rows = options.get('ttm')
    if not isinstance(rows, list) or len(rows) != ids[-1]+1 or not all(isinstance(r, dict) for r in rows):
        raise ValueError('Нужны параметры двух подсистем для каждого слоя.')
    columns = []
    for key, label, low, high in [('ce', 'Ce', 1e-3, 1e12), ('cl', 'Cl', 1e-3, 1e12),
                                   ('g', 'G', 0, 1e23), ('ke', 'κe', 0, 1e7), ('kl', 'κl', 0, 1e7)]:
        def value(row):
            if key == 'ce' and row.get('table'):
                # Replaced by the local table before any thermal calculation.
                return 1.
            return _num(row.get(key), label, low, high)
        columns.append(np.array([value(r) for r in rows])[ids])
    return (*columns, ids)


def conductance(radial, dz, k, fixed):
    """Pairwise symmetric links, no heat flux across zero-k interfaces."""
    centres, area, edges, _ = radial
    n = len(area)*len(dz)
    idx = np.arange(n).reshape(len(area), -1)
    gr = (2*np.pi*edges[1:-1]/np.diff(centres))[:, None]*(k*dz)
    with np.errstate(divide='ignore'):
        gz = area[:, None]*2/(dz[:-1]/k[:-1]+dz[1:]/k[1:])
    a = np.r_[idx[:-1].ravel(), idx[:, :-1].ravel()]
    b = np.r_[idx[1:].ravel(), idx[:, 1:].ravel()]
    link = np.r_[gr.ravel(), gz.ravel()]
    sink = np.zeros(n)
    if fixed:
        sink[idx[:, -1]] = area*2*k[-1]/dz[-1]
    off = sparse.coo_matrix((-link, (a, b)), shape=(n, n)).tocsc()
    off = off+off.T
    return off+sparse.diags(sink-np.asarray(off.sum(axis=1)).ravel()), sink


class ElectronEnergy:
    """Piecewise linear heat capacity with an exact continuous primitive."""

    def __init__(self, rows, ids, ambient):
        self.curves = []
        self.exceeded = set()
        self.ambient = ambient
        for i, row in enumerate(rows):
            text = row.get('table', '')
            if not text:
                continue
            try:
                entries = np.array([[float(v) for v in line.split()] for line in text.splitlines() if line.strip()])
                t, c = entries.T
                if (not 2 <= len(t) <= 500 or not np.all(np.isfinite(entries)) or
                        t[0] <= 0 or t[-1] > 1e8 or np.any(np.diff(t) <= 0) or
                        np.min(c) < 1e-3 or np.max(c) > 1e12):
                    raise ValueError
            except (TypeError, ValueError, AttributeError):
                raise ValueError(f'Слой {i+1}. Таблица Ce требует 2–500 строк «T Ce» с возрастающей T.') from None
            grid = np.r_[0., t]
            values = np.r_[c[0], c]
            slopes = np.r_[np.diff(values)/np.diff(grid), 0.]
            integral = np.r_[0., np.cumsum(np.diff(grid)*(values[:-1]+values[1:])*.5)]
            self.curves.append((i, ids == i, grid, values, slopes, integral))

    def evaluate(self, rise, ce, record=False):
        energy, derivative = rise*ce, ce.copy()
        for i, mask, grid, values, slopes, integral in self.curves:
            def primitive(temp):
                ix = np.searchsorted(grid, temp, side='right')-1
                delta = temp-grid[ix]
                return (integral[ix]+delta*(values[ix]+.5*slopes[ix]*delta),
                        values[ix]+slopes[ix]*delta)
            temp = self.ambient+rise[mask]
            if record and (min(self.ambient, temp.min()) < grid[1] or max(self.ambient, temp.max()) > grid[-1]):
                self.exceeded.add(i+1)
            u, derivative[mask] = primitive(temp)
            energy[mask] = u-primitive(self.ambient)[0]
        return energy, derivative


def solve(radial, dz, props, source, times, weights, ambient, rear, options, report, warnings):
    """Backward Euler in enthalpy, coupled Newton solve for tabulated Ce."""
    nr, nz = source.shape
    n = source.size
    if n > MAX_CELLS:
        raise ValueError('Для двух температур допускается до 8192 ячеек с областью остывания. Уменьшите сетку или число слоёв.')
    ce, cl, g, ke, kl, ids = props
    volume = (radial[1][:, None]*dz).ravel()
    electron, sink_e = conductance(radial, dz, ke, rear == 'fixed')
    lattice, sink_l = conductance(radial, dz, kl, rear == 'fixed')
    exchange = sparse.diags(volume*np.tile(g, nr))
    matrix = sparse.bmat([[electron+exchange, -exchange], [-exchange, lattice+exchange]], format='csc')
    sink = np.r_[sink_e, sink_l]
    ce, cl = np.tile(ce, nr), np.tile(cl, nr)
    model = ElectronEnergy(options['ttm'], np.tile(ids, nr), ambient)
    if model.curves:
        _, ce = model.evaluate(np.zeros(n), ce)
    capacity = np.r_[ce*volume, cl*volume]
    forcing = np.r_[source.ravel(), np.zeros(n)]
    rise, stored = np.zeros(2*n), np.zeros(2*n)
    history = [[0., ambient, ambient]]
    removed = 0.
    cached = None
    peak_maps = np.zeros((2, n))
    peak = np.zeros(2)
    for step, weight in enumerate(weights):
        dt = times[step+1]-times[step]
        if step % 10 == 0:
            report(100*step/len(weights), 'Температуры электронов и решётки')
        target = stored+weight*forcing
        if not model.curves:
            if cached is None or abs(dt-cached) > 1e-12*dt:
                lu = splu(matrix*dt+sparse.diags(capacity, format='csc'))
                cached = dt
            rise = lu.solve(target)
            stored = capacity*rise
        else:
            for _ in range(24):
                u, c = model.evaluate(rise[:n], ce)
                residual = np.r_[u*volume, capacity[n:]*rise[n:]]+dt*(matrix@rise)-target
                jac = matrix*dt+sparse.diags(np.r_[c*volume, capacity[n:]], format='csc')
                delta = splu(jac).solve(residual)
                rise -= delta
                if not np.isfinite(rise).all() or rise.min() <= -ambient:
                    raise ArithmeticError('Нефизическая температура. Проверьте Ce и временную сетку.')
                if np.max(np.abs(delta)/(ambient+np.abs(rise))) < 1e-10:
                    break
            else:
                raise ArithmeticError('Не сошлась итерация Ce. Уточните сетку или таблицу.')
            u, _ = model.evaluate(rise[:n], ce, record=True)
            stored = np.r_[u*volume, capacity[n:]*rise[n:]]
        removed += dt*float(sink@rise)
        fields = rise.reshape(2, n)
        current = fields.max(axis=1)
        for i in np.flatnonzero(current > peak):
            peak_maps[i] = fields[i]
            peak[i] = current[i]
        history.append([times[step+1]*1e9, ambient+current[0], ambient+current[1]])
    if model.exceeded:
        warnings.append('Te вне таблицы Ce, использовано крайнее значение. Слои '+', '.join(map(str, sorted(model.exceeded))))
    deposited = float(source.sum()*weights.sum())
    retained = float(stored.sum())
    error = abs(retained+removed-deposited)/deposited if deposited else 0.
    if not np.isfinite(error) or error > 1e-5 or not np.isfinite(rise).all():
        raise ArithmeticError('Нарушен баланс двух температур. Проверьте диапазон коэффициентов и длительность.')
    history = np.array(history)
    te, tl = [float(history[history[:, i].argmax(), 0]) for i in (1, 2)]
    if history[-1, 2] >= ambient+peak[1] and peak[1] > 0:
        warnings.append('Максимум решётки на конце интервала. Увеличьте время остывания для оценки задержки.')
    if abs(tl-te) <= times[1]*1e9 and peak[0] > 0 and peak[1] > 0:
        warnings.append('Задержка пиков не превышает начальный шаг по времени. Проверьте сходимость на сгущённой сетке.')
    if np.any(g > 0):
        relaxation = np.min(1/(g[g > 0]*(1/ce[:nz][g > 0]+1/props[1][g > 0])))
        if times[1] > relaxation/5:
            warnings.append('Шаг импульса велик относительно времени обмена при заданном Ce. Пики Te и задержку проверьте на более мелкой сетке.')
    return dict(model='two', history=history.tolist(), cells_r=nr, cells_z=nz,
                r_um=(radial[2]*1e6).tolist(), electron_peak_K=ambient+peak[0],
                lattice_peak_K=ambient+peak[1], electron_time_ns=te, lattice_time_ns=tl,
                lag_ns=tl-te, peak_fields_K=(ambient+peak_maps.reshape(2, nr, nz)).tolist(),
                energy_error=error, absorbed_uJ=deposited*1e6, retained_uJ=retained*1e6,
                removed_uJ=removed*1e6, electron_uJ=float(stored[:n].sum())*1e6,
                lattice_uJ=float(stored[n:].sum())*1e6)
