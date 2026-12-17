"""Bound-free channels. Stored binding uses vacuum thresholds throughout transport."""
import numpy as np
from scipy.constants import k, h, c, e, epsilon_0


def validate(opt, levels):
    if type(opt.get('ipd', False)) is not bool:
        raise ValueError('Понижение порогов задаётся переключателем.')
    rows = opt.get('excited', [])
    if not isinstance(rows, list) or len(rows) > 4:
        raise ValueError('До четырёх сечений возбуждённых уровней.')
    seen = set()
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3 or any(type(x) not in (float, int) for x in row)
                or row[0] not in (0, 1, 2) or not row[1] > 0 or tuple(row[:2]) not in levels
                or tuple(row[:2]) in seen or not 0 < row[2] <= 1e-14):
            raise ValueError('Нужны заряд 0–2, уникальный возбуждённый уровень из переходов в см⁻¹ и сечение до 10⁻¹⁴ м².')
        seen.add(tuple(row[:2]))
    if 'capture' in opt:
        table = opt['capture']
        if not isinstance(table, list) or not 2 <= len(table) <= 64:
            raise ValueError('Для рекомбинации задайте 2–64 строки.')
        prev = 0.
        for row in table:
            if (not isinstance(row, list) or len(row) != 7 or any(type(x) not in (float, int) for x in row)
                    or not 1 <= row[0] <= 1e9 or not row[0] > prev or any(not 0 <= x <= 1e-10 for x in row[1:])):
                raise ValueError('Нужны возрастающие Tₑ (1–10⁹ К), три RR и три DR от 0 до 10⁻¹⁰ м³/с.')
            prev = row[0]


def edges(opt, thresholds):
    rows = [(z, 0., s) for z, s in enumerate(opt.get('photo', [])) if s]
    rows.extend(opt.get('excited', []))
    for z, level, _ in rows:
        gap = thresholds[int(z)]-level*h*c*100/e
        if gap <= 0.:
            raise ValueError('Фотоионизация требует связанного уровня ниже порога заряда.')
        cut = h*c*1e9/(gap*e)
        yield from cut*np.array([.25, .5, .75, .875, 1.])
        if opt.get('ipd'):
            yield from cut*np.array([1.05, 1.125, 1.25, 1.5, 2.])


def debye(ne, temp):
    """Weak-coupling electron screening, first stage in eV."""
    inverse = np.sqrt(ne*e**2/(epsilon_0*k*np.maximum(temp, 1.)))
    return e*inverse/(4*np.pi*epsilon_0)


class Continuum:
    def __init__(self, opt):
        self.excited = opt.get('excited', [])
        self.ipd = opt.get('ipd', False)
        self.table = np.array(opt.get('capture', []), dtype=float)
        self.enabled = bool(self.excited or self.ipd or self.table.size)
        self.top = np.zeros(3)
        for row in opt['transitions']:
            z = int(row[5])
            if z < 3:
                self.top[z] = max(self.top[z], row[1]*100*h*c/e)
        self.peak = np.zeros(3)
        self.limited = self.outside = self.strong = False
        self.counts = np.zeros((2, 3))
        self.energy = np.zeros(2)
        self.exc_events = np.zeros(len(self.excited))
        self.history = []

    def sample(self, time):
        if self.enabled:
            self.history.append([time*1e9, *self.counts.ravel().tolist(), *(self.energy*1e12).tolist(),
                                 *self.peak.tolist(), *self.exc_events.tolist()])

    def result(self):
        return dict(history=self.history, excited=self.excited, limited=self.limited,
                    outside=self.outside, strong=self.strong)

    def shift(self, gas):
        if not self.ipd:
            return np.zeros((len(gas.ne), 3))
        # The bound-level solve may have just changed ee without a gas step.
        capacity = 1.5*k*gas.ne*gas.length
        temperature = np.divide(gas.ee, capacity, out=np.zeros_like(capacity), where=capacity > 0)
        base = debye(gas.ne, temperature)
        self.strong |= bool(np.any(base*e > k*np.maximum(1., temperature)))
        raw = base[:, None]*np.arange(1., 4.)
        # Keep the highest tracked level bound. The material supplies the
        # screening work on photoionization; reserve at most 25% of heavy heat.
        nuclei = gas.pop.sum(axis=1)
        budget = np.divide(.25*gas.eh, nuclei*e, out=np.zeros_like(nuclei), where=nuclei > 0)
        shift = np.minimum(raw, np.minimum(.5*(gas.threshold-self.top), np.maximum(0., budget[:, None])))
        self.limited |= bool(np.any(shift < raw))
        self.peak = np.maximum(self.peak, shift.max(axis=0))
        return shift

    def capture(self, gas, dt, edges):
        """Competing RR and DR hazards at frozen ne. Return J/m² in spectral bins."""
        t = np.maximum(gas.temp, 1.)
        self.outside |= bool(np.any((gas.ne > 0) & ((t < self.table[0, 0]) | (t > self.table[-1, 0]))))
        rates = np.array([np.interp(np.log(t), np.log(self.table[:, 0]), col)
                          for col in self.table[:, 1:].T]).reshape(2, 3, -1)
        total = rates.sum(axis=0)
        hazard = dt*gas.ne*total
        gas.stiff |= bool(np.any(hazard > 1.))
        count = gas.pop[:, 1:].T*(-np.expm1(-hazard))
        split = rates*np.divide(count, total, out=np.zeros_like(total), where=total > 0)
        shift = self.shift(gas).T
        electrons = gas.pop[:, 1:]@np.arange(1., 4.)
        kinetic = np.divide(gas.ee, electrons, out=np.zeros_like(electrons), where=electrons > 0)
        photon = (gas.threshold[:, None]-shift)*e+kinetic
        self.counts += np.sum(split*gas.area, axis=2)
        self.energy += np.sum(split*photon*gas.area, axis=(1, 2))
        gas.pop[:, 1:] -= count.T
        # Remove the old ions first, then inject ground states. Even if the
        # net charge change vanishes the captured ions lost their excitation.
        if any(z > 0 for z in gas.cr.groups):
            gas.eh += gas.cr.reconcile(gas.pop)
        gas.pop[:, :3] += count.T
        gas.ee *= np.maximum(0., 1.-np.divide(count.sum(axis=0), electrons,
                                              out=np.zeros_like(electrons), where=electrons > 0))
        gas.eh += np.sum(count*shift, axis=0)*e+gas.cr.reconcile(gas.pop)
        gas.state()
        radiation = np.zeros((len(edges), len(t)))
        group = np.searchsorted(edges[:-1], h*c*1e9/photon)
        for idx, power in zip(group, count*photon):
            radiation[idx, np.arange(len(t))] += power
        return radiation
