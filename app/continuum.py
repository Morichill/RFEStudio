"""Bound-free channels. Stored binding uses vacuum thresholds throughout transport."""
import numpy as np
import dense
from scipy.constants import k, h, c, e, epsilon_0


def validate(opt, levels):
    dense.validate(opt, levels)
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
    import quantum
    quantum.validate(opt.get('dense', {}), levels, opt)


def edges(opt, thresholds):
    cfg = opt.get('dense', {})
    for z, w, _, parent, _, aa, *_ in cfg.get('auto', []):
        if (w-parent)*h*c*100/e <= thresholds[int(z)] and aa:
            raise ValueError('Энергия автоионизации должна быть выше порога выхода к родителю.')
    for z, level, *_ in cfg.get('branches', []):
        if thresholds[int(z)] <= level*h*c*100/e:
            raise ValueError('Уровень каскада должен лежать ниже порога ионизации.')
    rows = [(z, 0., s) for z, s in enumerate(opt.get('photo', [])) if s]
    rows.extend(opt.get('excited', []))
    for z, level, _ in rows:
        gap = thresholds[int(z)]-level*h*c*100/e
        if gap <= 0.:
            raise ValueError('Фотоионизация требует связанного уровня ниже порога заряда.')
        cut = h*c*1e9/(gap*e)
        yield from cut*np.array([.25, .5, .75, .875, 1.])
        if opt.get('ipd') or cfg.get('screen'):
            yield from cut*np.array([1.05, 1.125, 1.25, 1.5, 2.])


def debye(ne, temp):
    """Weak-coupling electron screening, first stage in eV."""
    inverse = np.sqrt(ne*e**2/(epsilon_0*k*np.maximum(temp, 1.)))
    return e*inverse/(4*np.pi*epsilon_0)


class Continuum:
    def __init__(self, opt):
        self.excited = opt.get('excited', [])
        self.cfg = cfg = opt.get('dense', {})
        self.model = cfg.get('screen')
        from quantum import Quantum
        self.quantum = Quantum(cfg)
        self.fermi = bool(cfg.get('fermi') or self.quantum.cold or self.quantum.pauli)
        self.ipd = bool(opt.get('ipd') or self.model)
        self.adas = None
        if 'adas' in cfg:
            d = cfg['adas']
            x, y = np.array(d['density']), np.array(d['temperature'])
            self.adas = x, y, np.array(d['log_acd']).reshape(-1, len(y), len(x))
        self.extra = np.zeros(8)  # peak TF, FF, FB, satellite, cascades, 3 ACD stages
        self.log = []
        self.cooling_limit = self.branch_limit = False
        self.table = np.array(opt.get('capture', []), dtype=float)
        self.recombines = bool(self.table.size or self.adas)
        self.enabled = bool(self.excited or self.ipd or self.recombines or cfg)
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
            if self.cfg:
                self.log.append([time*1e9, *self.extra.tolist()])

    def result(self):
        extra = {}
        if self.cfg:
            extra['dense'] = dict(history=self.log, model=self.model, fermi=self.fermi,
                                  adas=self.adas is not None, cooling_limit=self.cooling_limit,
                                  branch_limit=self.branch_limit)
        if self.quantum.active:
            extra['quantum'] = self.quantum.result()
        return dict(**extra, history=self.history, excited=self.excited, limited=self.limited,
                    outside=self.outside, strong=self.strong)

    def shift(self, gas):
        if not self.ipd:
            return np.zeros((len(gas.ne), 3))
        # The bound-level solve may have just changed ee without a gas step.
        capacity = 1.5*k*gas.ne*gas.length
        temperature = np.divide(gas.ee, capacity, out=np.zeros_like(capacity), where=capacity > 0)
        if self.fermi:
            temperature = dense.temperature(temperature, gas.ne)
        nuclear = self.cfg.get('nuclear') if self.model == 'ek' else 0
        if gas.gpu:
            from dense_gpu import screen
            output = screen(gas, temperature, self.model, self.top, nuclear)
            base, shift = output[:, 3], output[:, :3]
        else:
            nuclei = gas.pop.sum(axis=1)
            base = dense.screening(self.model, gas.ne, nuclei/gas.length, temperature, nuclear)
            budget = np.divide(.25*gas.eh, nuclei*e, out=np.zeros_like(nuclei), where=nuclei > 0)
            shift = np.minimum(base[:, None]*np.arange(1., 4.),
                               np.minimum(.5*(gas.threshold-self.top), np.maximum(0., budget[:, None])))
        self.strong |= bool(np.any(base*e > k*np.maximum(1., temperature)))
        raw = base[:, None]*np.arange(1., 4.)
        self.limited |= bool(np.any(shift < raw))
        self.peak = np.maximum(self.peak, shift.max(axis=0))
        return shift

    def _rates(self, gas, t, dt):
        if self.adas:
            x, y, _ = self.adas
            a = np.log10(np.maximum(gas.ne, 1e-300))-6.
            b = np.log10(t*k/e)
            outside = (a < x[0]) | (a > x[-1]) | (b < y[0]) | (b > y[-1])
        else:
            outside = (t < self.table[0, 0]) | (t > self.table[-1, 0])
        self.outside |= bool(np.any((gas.ne > 0) & outside))
        if gas.gpu:
            from dense_gpu import capture
            return capture(gas, dt, self.adas, self.table, t)
        if self.adas:
            from adas import interpolate
            rates = np.zeros((2, 3, len(t)))
            rates[0, :len(self.adas[2])] = interpolate(self.adas, a, b)
        else:
            rates = np.array([np.interp(np.log(t), np.log(self.table[:, 0]), col)
                              for col in self.table[:, 1:].T]).reshape(2, 3, -1)
        total = rates.sum(axis=0)
        hazard = dt*gas.ne*total
        gas.stiff |= bool(np.any(hazard > 1.))
        count = gas.pop[:, 1:].T*(-np.expm1(-hazard))
        electrons = gas.pop[:, 1:]@np.arange(1., 4.)
        gas.ee *= np.maximum(0., 1.-np.divide(count.sum(axis=0), electrons,
                                              out=np.zeros_like(electrons), where=electrons > 0))
        gas.pop[:, 1:] -= count.T
        gas.pop[:, :3] += count.T
        return rates*np.divide(count, total, out=np.zeros_like(total), where=total > 0)

    def capture(self, gas, dt, edges, satellites=()):
        """Return spectral J/m². Debit thermal emission and capture separately."""
        radiation = np.zeros((len(edges), len(gas.ne)))
        if self.cfg:
            self.extra[0] = max(self.extra[0], dense.FERMI*gas.ne.max()**(2/3))
        if self.cfg.get('gaunt'):
            ff = dense.bremsstrahlung(gas, dt, self.cfg['gaunt'])
            self.cooling_limit |= bool(np.any(ff > .25*gas.ee))
            ff = np.minimum(ff, .25*gas.ee)
            radiation += dense.spectrum(edges, gas.temp)*ff
            self.extra[1] += (ff@gas.area)*1e12
            gas.ee -= ff
            gas.state()
        if self.quantum.rows:
            self.quantum.resonances(gas, dt, radiation, iter(satellites))
        if not self.recombines:
            return radiation
        t = np.maximum(gas.temp, 1.)
        shift = self.shift(gas).T
        electrons = gas.pop[:, 1:]@np.arange(1., 4.)
        kinetic = np.divide(gas.ee, electrons, out=np.zeros_like(electrons), where=electrons > 0)
        before = gas.pop.copy()
        if self.quantum.cold:
            initial = gas.sea()
        split = self._rates(gas, t, dt)
        count = split.sum(axis=0)
        if self.quantum.cold:
            removed = count.sum(axis=0)
            kinetic += np.divide(np.maximum(0., initial-gas.sea()), removed,
                                 out=np.zeros_like(removed), where=removed > 0.)
        # Reconcile lost ions before admitting products, including when net dZ=0.
        if any(z > 0 for z in gas.cr.groups):
            before[:, 1:] = np.maximum(0., before[:, 1:]-count.T)
            gas.eh += gas.cr.reconcile(before)
        gas.eh += gas.cr.reconcile(gas.pop)
        if self.adas:
            # Effective ACD includes nonradiative channels. Trap the full release.
            self.extra[5:] += count@gas.area
            gas.eh += np.sum(count*(gas.threshold[:, None]*e+kinetic), axis=0)
        else:
            self.counts += np.sum(split*gas.area, axis=2)
            gas.eh += np.sum(count*shift, axis=0)*e
            binding = (gas.threshold[:, None]-shift)*e
            self._emit(gas, split, binding, kinetic, edges, radiation, t, iter(satellites))
        gas.state()
        return radiation

    def _emit(self, gas, split, binding, kinetic, edges, radiation, t, satellites):
        cr = gas.cr
        def deposit(count, gap, channel):
            photon = gap+kinetic
            power = count*photon
            self.energy[channel] += power@gas.area
            if channel == 0 and self.cfg.get('free_bound'):
                radiation[:] += power*dense.spectrum(edges, t, gap)
                self.extra[2] += (power@gas.area)*1e12
            else:
                idx = np.searchsorted(edges[:-1], h*c*1e9/photon)
                radiation[idx, np.arange(len(t))] += power

        remaining = split.copy()
        for z, level, rr, dr, lam, width in self.cfg.get('branches', []):
            z = int(z)
            target = cr.index[z, level]
            gap = binding[z]-cr.energy[target]
            fed = rr*split[0, z]
            remaining[0, z] -= fed
            if rr:
                deposit(fed, gap, 0)
            if dr:
                from spatial import line_profile
                ids, _, _, _, _, offsets, widths = next(satellites)
                photon = h*c*1e9/lam
                # Resonance requires E_res >= 0. Draw only the difference
                # from the mean kinetic energy already debited by _rates.
                resonance = photon-gap
                extra = resonance-kinetic
                desired = dr*split[1, z]
                take = np.where(resonance >= 0., desired, 0.)
                maximum = np.divide(gas.ee, extra, out=take.copy(), where=extra > 0.)
                take = np.minimum(take, maximum)
                self.branch_limit |= bool(np.any(take < desired))
                gas.ee = np.maximum(0., gas.ee-take*extra)
                remaining[1, z] -= take
                fed += take
                phi = line_profile(offsets, widths, lam, width, gas.atom, gas.heavy, gas.gpu)
                radiation[ids] += phi*widths[:, None]*(take*photon)
                energy = (take@gas.area)*photon
                self.extra[3] += energy*1e12
                self.energy[1] += energy
            cr.values[:, cr.index[z, 0]] -= fed
            cr.values[:, target] += fed
            self.extra[4] += fed@gas.area
        empty = gas.pop[:, 1:].sum(axis=1) == 0
        gas.eh[empty] += gas.ee[empty]
        gas.ee[empty] = 0.
        for z in range(3):
            for channel in range(2):
                deposit(np.maximum(remaining[channel, z], 0.), binding[z], channel)
