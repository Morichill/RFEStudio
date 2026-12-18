"""Time-dependent bound levels per ion. Stored columns in m^-2, energies in J."""
import numpy as np
from scipy.constants import h, c, k


def advance(columns, edges, dt):
    """Backward Euler for a conservative transition generator with frozen rates."""
    matrix = np.broadcast_to(np.eye(columns.shape[1]), (*columns.shape, columns.shape[1])).copy()
    for source, target, rate in edges:
        matrix[:, source, source] += dt*rate
        matrix[:, target, source] -= dt*rate
    result = np.linalg.solve(matrix, columns[..., None])[..., 0]
    if not np.isfinite(result).all() or np.any(result < -1e-10*columns.sum(axis=1, keepdims=True)):
        raise ArithmeticError('Неустойчивый шаг кинетики уровней. Уменьшите шаг времени или проверьте силы столкновений.')
    result = np.maximum(result, 0.)
    result *= (columns.sum(axis=1)/np.maximum(result.sum(axis=1), 1e-300))[:, None]
    return result


class Excitation:
    def __init__(self, cfg, cells):
        self.rows = cfg['transitions']
        self.index = {}
        self.edges = []
        for row, upsilon in zip(self.rows, cfg['upsilon']):
            low, high, gl, gu, rate, z, _ = row
            i = self.index.setdefault((int(z), low), len(self.index))
            j = self.index.setdefault((int(z), high), len(self.index))
            self.edges.append((i, j, gl, gu, rate, upsilon))
        for z, w, _, parent, *_ in cfg.get('dense', {}).get('auto', []):
            self.index.setdefault((int(z), w), len(self.index))
            self.index.setdefault((int(z)+1, parent), len(self.index))
        self.groups = {z: [i for (q, _), i in self.index.items() if q == z] for z, _ in self.index}
        self.energy = np.array([w*100*h*c for _, w in self.index])
        self.values = np.zeros((cells, len(self.index)))
        self.table = np.array(cfg.get('rates', []), dtype=float)
        self.pump = cfg.get('pump', False)
        self.sigma = np.array(cfg.get('photo', [0., 0., 0.]))
        from continuum import Continuum
        self.continuum = Continuum(cfg)
        self.photo_rows = self.rows.copy()
        self.photo_edges = self.edges.copy()
        weights = {(r[5], r[i]): r[2+i] for r in self.rows for i in (0, 1)}
        weights.update({(r[0], r[1]): r[2] for r in self.continuum.quantum.rows})
        for z, w, ga, _, _, _, final, ar, width, *_ in self.continuum.quantum.rows:
            if ar:
                gl = weights[z, final]
                self.photo_rows.append([final, w, gl, ga, ar, z, width])
                self.photo_edges.append((self.index[z, final], self.index[z, w], gl, ga, ar, 0.))
        self.optical = self.pump or self.sigma.any() or bool(self.continuum.excited)
        self.events = np.zeros(3+len(self.photo_edges))
        self.electron_J = 0.
        self.saturated = 0
        self.width_peak = np.zeros(len(self.photo_edges))
        self.extrapolated = False
        self.history = []
        self.light_history = []
        self.limited = 0
        self.inverted = 0

    def sample(self, time, area):
        # End-of-step populations include transport, escape and charge exchange.
        counts = np.sum(area[:, None]*self.values, axis=0)
        energy = float(np.sum(counts*self.energy)*1e12)
        self.continuum.sample(time)
        self.history.append([time*1e9, energy, *counts.tolist()])
        if self.optical or self.table.size:
            self.light_history.append([time*1e9, self.electron_J*1e12, *self.events.tolist(),
                                       *self.width_peak.tolist()])

    def coefficient(self, column, t):
        return np.interp(np.log(np.maximum(1., t)), np.log(self.table[:, 0]), self.table[:, column])

    def width(self, j, t, ne):
        width = self.photo_rows[j][-1]
        if j >= len(self.edges) or not self.table.size:
            return width
        self.extrapolated |= bool(np.any((ne > 0) & ((t < self.table[0, 0]) | (t > self.table[-1, 0]))))
        extra = self.coefficient(1+len(self.edges)+j, t)*(ne/1e23)
        self.width_peak[j] = max(self.width_peak[j], extra.max())
        return width+extra

    def stored(self):
        return np.sum(self.values*self.energy, axis=1)

    def reconcile(self, ions):
        # Charge-state losses remove a representative sample. Newly formed
        # ions enter their ground state. Return released excitation in J/m².
        before = self.stored()
        for z, ids in self.groups.items():
            total = self.values[:, ids].sum(axis=1)
            self.values[:, ids] *= np.divide(ions[:, z], total, out=np.ones_like(total), where=total > ions[:, z])[:, None]
            self.values[:, self.index[z, 0]] += np.maximum(ions[:, z]-total, 0.)
        return before-self.stored()

    def solve(self, temperature, ne, dt):
        # Freeze the rates at the trial end-of-step electron temperature.
        t = np.maximum(temperature, 1.)
        common = 8.629e-12*ne/np.sqrt(t)
        pauli = self.continuum.quantum.pauli
        if pauli:
            import quantum
            tf = quantum.FERMI*ne**(2/3)
            mu = quantum.eta(tf, t)
        edges = []
        for r, (i, j, gl, gu, rate, upsilon) in enumerate(self.edges):
            if self.table.size:
                upsilon = self.coefficient(1+r, t)
            jump = self.energy[j]-self.energy[i]
            if pauli:
                upsilon = upsilon*quantum.collision(mu, tf/t, jump/(k*t))
            edges.extend(((i, j, common*upsilon/gl*np.exp(-jump/(k*t))),
                          (j, i, common*upsilon/gu+rate)))
        if len(self.edges) == 1:
            total = self.values[:, 0]+self.values[:, 1]
            up, down = dt*edges[0][2], dt*edges[1][2]
            upper = (self.values[:, 1]+total*up)/(1.+up+down)
            values = self.values.copy()
            values[:, 0], values[:, 1] = total-upper, upper
        else:
            values = advance(self.values, edges, dt)
            for ids in self.groups.values():
                values[:, ids] *= (self.values[:, ids].sum(axis=1)/
                                    np.maximum(values[:, ids].sum(axis=1), 1e-300))[:, None]
        return values, self.cost(values, dt)

    def cost(self, values, dt):
        # Debit excitation and escaped bound-bound photons only once.
        cost = np.sum((values-self.values)*self.energy, axis=1)
        for i, j, _, _, rate, _ in self.edges:
            cost += dt*rate*values[:, j]*(self.energy[j]-self.energy[i])
        return cost

    def step(self, plume, dt):
        if self.values.any():
            # At frozen electron density, solve Ee' + delta Eexc + Ephot = Ee.
            # This avoids overexciting a cool electron bath at stiff rates.
            capacity = 1.5*k*plume.ne*plume.length
            active = capacity > 0.
            low = np.zeros_like(capacity)
            high = plume.ee+self.stored()
            if getattr(plume, 'gpu', None):
                from excitation_gpu import solve
                values, trial = solve(plume.gpu, self, plume, capacity, dt)
                cost = self.cost(values, dt)
            else:
                for _ in range(44 if active.any() else 1):
                    trial = .5*(low+high)
                    t = np.divide(trial, capacity, out=np.zeros_like(trial), where=active)
                    if self.continuum.fermi:
                        from dense import temperature
                        t = temperature(t, plume.ne)
                    values, cost = self.solve(t, plume.ne, dt)
                    above = trial+cost > plume.ee
                    high = np.where(above, trial, high)
                    low = np.where(above, low, trial)
            if np.any(active & (abs(trial+cost-plume.ee) > 1e-8*(plume.ee+self.stored())+1e-30)):
                raise ArithmeticError('Не сошёлся баланс электронов и уровней. Проверьте скорости переходов и шаг.')
            self.limited += int(np.count_nonzero(active & (cost > .95*plume.ee)))
            plume.ee[active] = np.maximum(0., plume.ee[active]-cost[active])
            self.values = values
            for i, j, gl, gu, _, _ in self.edges:
                self.inverted += int(np.count_nonzero(self.values[:, j] > self.values[:, i]*gu/gl))
        return {key: self.values[:, i]/plume.length for key, i in self.index.items()}
