"""Bound-free and net bound-bound photon channels for the laser and diffuse field."""
import numpy as np
from scipy.constants import c, e, h, k
from scipy.special import voigt_profile

FAILURE = 'Не сошлось ограничение фотопереходов. Уменьшите шаг времени или проверьте сечения.'


def cross_section(wavelength, threshold, sigma):
    """Threshold power law; wavelength in nm, ionization potential in eV."""
    x = np.asarray(wavelength)*(threshold*e/(h*c*1e9))
    return sigma*np.where(x <= 1.+1e-14, x, 0.)**3


class Channels:
    """Frozen opacities, then conservative transfer of the accepted photons."""
    def __init__(self, gas, wavelength):
        cr = self.cr = gas.cr
        self.gas = gas
        self.parts = []
        self.available = {}
        self.shift = cr.continuum.shift(gas)
        self.targets = [(z, 0., s) for z, s in enumerate(cr.sigma)]+cr.continuum.excited
        for j, (z, level, sigma) in enumerate(self.targets):
            if not sigma:
                continue
            z = int(z)
            key = (z, level)
            source = cr.values[:, cr.index[key]] if key in cr.index else gas.pop[:, z]
            gap = gas.threshold[z]-level*100*h*c/e-self.shift[:, z]
            cross = cross_section(wavelength[:, None], gap, sigma)
            ids = np.flatnonzero(cross.any(axis=1))
            if cr.continuum.quantum.pauli and len(ids):
                # Discard subthreshold bands before sending the excess
                # energies to OpenCL. They have identically zero opacity.
                from quantum import photo_vacancy
                cross[ids] *= photo_vacancy(gas, h*c*1e9/wavelength[ids, None]-gap*e)
                ids = np.flatnonzero(cross.any(axis=1))
            if len(ids):
                self.available[key] = source
                self.parts.append((j, key, ids, cross[ids]*(source/gas.length),
                                   h*c*1e9/wavelength[ids, None]))

    def line(self, j, ids, alpha):
        i, u = self.cr.photo_edges[j][:2]
        row = self.cr.photo_rows[j]
        key = (int(row[5]), row[0])
        self.available[key] = self.cr.values[:, i]
        self.parts.append((len(self.targets)+j, key, ids, alpha, self.cr.energy[u]-self.cr.energy[i]))

    def opacity(self, base):
        result = base.copy()
        for _, _, ids, alpha, _ in self.parts:
            result[ids] += alpha
        return result

    def accept(self, fluence):
        """Fluence J/m² integrated over directions. Retry if absorbers run out."""
        cr, gas = self.cr, self.gas
        n = len(self.targets)
        events = np.zeros((n+len(cr.photo_edges), len(gas.mass)))
        work = np.zeros_like(gas.mass)
        taken = np.zeros_like(gas.mass)
        electrons = np.zeros_like(gas.mass)
        demand = {key: np.zeros_like(gas.mass) for key in self.available}
        for r, key, ids, alpha, energy in self.parts:
            absorbed = alpha*fluence[ids]*gas.length
            events[r] = np.sum(absorbed/energy, axis=0)
            taken += absorbed.sum(axis=0)
            demand[key] += events[r]
            if r < n:
                z, level = key
                gap = (gas.threshold[z]-self.shift[:, z])*e-level*100*h*c
                electrons += np.sum(absorbed*np.maximum(0., 1.-gap/energy), axis=0)
                work += events[r]*self.shift[:, z]*e
        # Share the supply across transitions starting in the same state.
        # For a single driven pair also stop at equal N/g, never create gain.
        retry = False
        for r, key, ids, alpha, energy in self.parts:
            wanted, supply = demand[key], self.available[key]
            if r >= n:
                i, u, gl, gu = cr.photo_edges[r-n][:4]
                supply = np.maximum(0., supply-cr.values[:, u]*(gl/gu))
                wanted = wanted+events[r]*(gl/gu)
            excess = (wanted > supply) & (events[r] > 0.)
            if excess.any():
                alpha[:, excess] *= .995*supply[excess]/wanted[excess]
                cr.saturated += int(excess.sum())
                retry = True
        if gas.cold_enabled:
            from quantum import cold
            old = gas.pop[:, 1:]@np.arange(1., 4.)
            sea_cost = cold(old+events[:n].sum(axis=0), gas.length, gas.gpu)-gas.sea()
            deficit = sea_cost > gas.ee+electrons
            if deficit.any():
                # Convexity also bounds the cost on every reduced retry.
                scale = .995*gas.ee[deficit]/(sea_cost-electrons)[deficit]
                for r, _, _, alpha, _ in self.parts:
                    if r < n:
                        alpha[:, deficit] *= scale
                retry = True
                cr.saturated += int(deficit.sum())
        if retry:
            return None
        if not events.any():
            return taken
        if gas.gpu:
            from excitation_gpu import absorb
            absorb(gas.gpu, cr, gas, events)
        else:
            for (z, level, _), count in zip(self.targets, events):
                z = int(z)
                gas.pop[:, z] -= count
                gas.pop[:, z+1] += count
                if (z, level) in cr.index:
                    cr.values[:, cr.index[z, level]] -= count
                if (z+1, 0.) in cr.index:
                    cr.values[:, cr.index[z+1, 0.]] += count
            for count, (i, u, *_) in zip(events[n:], cr.photo_edges):
                cr.values[:, i] -= count
                cr.values[:, u] += count
        gas.ee += electrons
        if gas.cold_enabled:
            gas.ee -= sea_cost
        gas.eh -= work
        totals = np.sum(events*gas.area, axis=1)
        cr.events[:3] += totals[:3]
        cr.events[3:] += totals[n:]
        cr.continuum.exc_events += totals[3:n]
        cr.electron_J += electrons@gas.area
        gas.state()
        return taken


def laser_channels(gas):
    """Monochromatic beam. Resolve resonance directly, without group averaging."""
    wavelength = 2*np.pi*c*1e9/gas.omega
    channels = Channels(gas, np.array([wavelength]))
    cr = gas.cr
    if cr.pump:
        for j, (i, u, gl, gu, rate, _) in enumerate(cr.photo_edges):
            lam = h*c*1e9/(cr.energy[u]-cr.energy[i])
            if abs(wavelength-lam) > 32*cr.photo_rows[j][-1]:
                continue
            width = cr.width(j, gas.temp, gas.ne)
            doppler = lam*np.sqrt(k*np.maximum(gas.heavy, 0.)/gas.atom)/c
            if gas.gpu:
                from profile_gpu import profile
                phi = profile(gas.gpu, [wavelength-lam], [1.], doppler, width, False)[0]
            else:
                phi = voigt_profile(wavelength-lam, doppler, width/2)
            net = np.maximum(0., cr.values[:, i]*(gu/gl)-cr.values[:, u])/gas.length
            alpha = phi*net*rate*(lam*1e-9)**4*1e9/(8*np.pi*c)
            channels.line(j, np.array([0]), alpha[None, :])
    return channels
