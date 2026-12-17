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
        for z, sigma in enumerate(cr.sigma):
            if not sigma:
                continue
            key = (z, 0.)
            ground = cr.values[:, cr.index[key]] if key in cr.index else gas.pop[:, z]
            cross = cross_section(wavelength, gas.threshold[z], sigma)
            ids = np.flatnonzero(cross)
            if len(ids):
                self.available[key] = ground
                self.parts.append((z, key, ids, cross[ids, None]*(ground/gas.length),
                                   h*c*1e9/wavelength[ids, None]))

    def line(self, j, ids, alpha):
        i, u = self.cr.edges[j][:2]
        row = self.cr.rows[j]
        key = (int(row[5]), row[0])
        self.available[key] = self.cr.values[:, i]
        self.parts.append((3+j, key, ids, alpha, self.cr.energy[u]-self.cr.energy[i]))

    def opacity(self, base):
        result = base.copy()
        for _, _, ids, alpha, _ in self.parts:
            result[ids] += alpha
        return result

    def accept(self, fluence):
        """Fluence J/m² integrated over directions. Retry if absorbers run out."""
        cr, gas = self.cr, self.gas
        events = np.zeros((len(cr.events), len(gas.mass)))
        taken = np.zeros_like(gas.mass)
        electrons = np.zeros_like(gas.mass)
        demand = {key: np.zeros_like(gas.mass) for key in self.available}
        for r, key, ids, alpha, energy in self.parts:
            absorbed = alpha*fluence[ids]*gas.length
            events[r] = np.sum(absorbed/energy, axis=0)
            taken += absorbed.sum(axis=0)
            demand[key] += events[r]
            if r < 3:
                electrons += np.sum(absorbed*np.maximum(0., 1.-gas.threshold[r]*e/energy), axis=0)
        # Share the supply across transitions starting in the same state.
        # For a single driven pair also stop at equal N/g, never create gain.
        retry = False
        for r, key, ids, alpha, energy in self.parts:
            wanted, supply = demand[key], self.available[key]
            if r >= 3:
                i, u, gl, gu = cr.edges[r-3][:4]
                supply = np.maximum(0., supply-cr.values[:, u]*(gl/gu))
                wanted = wanted+events[r]*(gl/gu)
            excess = (wanted > supply) & (events[r] > 0.)
            if excess.any():
                alpha[:, excess] *= .995*supply[excess]/wanted[excess]
                cr.saturated += int(excess.sum())
                retry = True
        if retry:
            return None
        if not events.any():
            return taken
        if gas.gpu:
            from excitation_gpu import absorb
            absorb(gas.gpu, cr, gas, events)
        else:
            for z, count in enumerate(events[:3]):
                gas.pop[:, z] -= count
                gas.pop[:, z+1] += count
                for q, delta in ((z, -count), (z+1, count)):
                    if (q, 0.) in cr.index:
                        cr.values[:, cr.index[q, 0.]] += delta
            for count, (i, u, *_) in zip(events[3:], cr.edges):
                cr.values[:, i] -= count
                cr.values[:, u] += count
        gas.ee += electrons
        cr.events += np.sum(events*gas.area, axis=1)
        cr.electron_J += electrons@gas.area
        gas.state()
        return taken


def laser_channels(gas):
    """Monochromatic beam. Resolve resonance directly, without group averaging."""
    wavelength = 2*np.pi*c*1e9/gas.omega
    channels = Channels(gas, np.array([wavelength]))
    cr = gas.cr
    if cr.pump:
        for j, (i, u, gl, gu, rate, _) in enumerate(cr.edges):
            lam = h*c*1e9/(cr.energy[u]-cr.energy[i])
            if abs(wavelength-lam) > 32*cr.rows[j][-1]:
                continue
            width = cr.width(j, gas.temp, gas.ne)
            doppler = lam*np.sqrt(k*np.maximum(gas.heavy, 0.)/gas.atom)/c
            phi = voigt_profile(wavelength-lam, doppler, width/2)
            net = np.maximum(0., cr.values[:, i]*(gu/gl)-cr.values[:, u])/gas.length
            alpha = phi*net*rate*(lam*1e-9)**4*1e9/(8*np.pi*c)
            channels.line(j, np.array([0]), alpha[None, :])
    return channels
