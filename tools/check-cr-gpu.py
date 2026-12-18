"""Compare the CR kernels with the CPU on a named OpenCL FP64 adapter."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import numpy as np
from scipy.constants import k, h, c

from excitation import Excitation
from particle_gpu import GPU
from tests.test_photo import sample


def kinetic(rows, gpu, table):
    n = len(rows)
    cfg = dict(transitions=rows, upsilon=[.5]*n)
    if table:
        cfg['rates'] = [[100]+[.01]*(2*n), [1e5]+[1.]*(2*n)]
    ne = np.geomspace(1e18, 1e25, 2048)
    levels = Excitation(cfg, len(ne))
    gas = SimpleNamespace(ne=ne, ee=1.5*k*ne*15000, length=np.ones_like(ne), gpu=gpu)
    levels.reconcile(np.column_stack([ne, ne*.3, ne*.2, ne*.1]))
    for _ in range(3):
        levels.step(gas, 1e-10)
    return np.column_stack((levels.values, gas.ee))


def laser(wavelength, intensity, gpu):
    gas = sample()
    gas.gpu = gpu
    gas.omega = 2*np.pi*c*1e9/wavelength
    transmitted, _ = gas.optics(np.full(25, intensity), 1.)
    np.testing.assert_allclose(gas.u, gas.absorbed, rtol=1e-10, atol=1e-28)
    return np.r_[gas.pop.ravel(), gas.cr.values.ravel(), gas.ee, gas.cr.events, transmitted]


def profiles(gpu):
    from scipy.special import voigt_profile
    from profile_gpu import profile
    x = np.r_[0., np.geomspace(.00001, 1e3, 128)]
    sigma = np.r_[0., np.geomspace(1e-6, 1e2, 1000)]
    widths = np.linspace(.001, .02, len(x))
    for fwhm in (1e-5, .02, 1000.):
        a = profile(gpu, x, widths, sigma, fwhm, False)
        b = voigt_profile(x[:, None], sigma, .5*fwhm)
        print('FWHM', fwhm, 'max relative and peak-scaled differences',
              abs(a/b-1).max(), (abs(a-b)/b[0]).max())
        np.testing.assert_allclose(a/b[0], b/b[0], rtol=1e-11, atol=1e-13)
        normalized = profile(gpu, x, widths, sigma, fwhm)
        np.testing.assert_allclose(np.sum(normalized*widths[:, None], axis=0), 1., rtol=1e-13)


def acd_case(gpu):
    from tests.test_dense import gas_with_adas
    gas = gas_with_adas()
    gas.gpu = gpu
    gas.pop[:] = np.geomspace(1e14, 1e22, len(gas.ne))[:, None]
    gas.ee = 1.5*k*(gas.pop@np.arange(4.))*np.geomspace(100., 1e6, len(gas.ne))
    gas.cr.reconcile(gas.pop)
    gas.state()
    model = gas.cr.continuum
    shift = model.shift(gas)
    before = gas.u.copy()
    model.capture(gas, 1.e-11, np.array([200., 0.]))
    np.testing.assert_allclose(gas.u, before, rtol=1e-12)
    return np.r_[shift.ravel(), gas.pop.ravel(), gas.ee, gas.eh, model.extra]


def quantum_case(gpu):
    from tests.test_quantum import plasma, radiate, ROW
    from quantum import photo_vacancy
    rows = [[0, 80000, 6, 0, 2, 1.e9, 72000, 3.e10, .06], ROW]
    gas = plasma(cold=True, pauli=True, auto=rows, screen='sp')
    gas.gpu = gpu
    n = len(gas.mass)
    gas.pop[:, 1] = np.geomspace(1.e15, 1.e23, n)
    gas.mass = gas.pop.sum(axis=1)*gas.atom
    gas.ee = 1.5*k*gas.pop[:, 1]*np.geomspace(1.e6, 300., n)
    gas.eh = 1.5*k*gas.pop.sum(axis=1)*1.e4
    gas.cr.reconcile(gas.pop)
    gas.state()
    initial = gas.u.copy()
    vacancies = photo_vacancy(gas, np.geomspace(.01, 100., 15)[:, None]*k*gas.temp)
    light = radiate(gas, 1.e-13)
    gas.cfg['recombine'] = 0.
    gas.react(1.e-14)
    np.testing.assert_allclose(gas.u+light, initial, rtol=1.e-10)
    return np.r_[gas.pop.ravel(), gas.cr.values.ravel(), gas.ee, gas.eh, gas.pressure,
                 vacancies.ravel(), gas.cr.continuum.quantum.yields.ravel()]


def compare(adapter):
    gpu = GPU(adapter, 256, True, True, True)
    print(gpu.name)
    try:
        profiles(gpu)
        np.testing.assert_allclose(quantum_case(gpu), quantum_case(None), rtol=1e-8, atol=1e-13)
        print('Fermi pressure, vacancies and multi-resonance cascade passed')
        np.testing.assert_allclose(acd_case(gpu), acd_case(None), rtol=1e-10, atol=1e-25)
        print('ADAS ACD, Ecker-Kroll, charge and energy passed')
        cascade = [[0, 9000, 1, 3, 1e7, 0, .05], [9000, 22000, 3, 5, 4e7, 0, .05],
                   [0, 17000, 3, 2, 3e7, 1, .05], [0, 24000, 1, 5, 3e8, 2, .05]]
        separate = [[0, 9000+z*4000, 1, 3, 1e7, z, .05] for z in range(4)]
        for rows in [cascade[:i] for i in range(1, 5)]+[separate]:
            for table in (True, False):
                a, b = [kinetic(rows, device, table) for device in (gpu, None)]
                np.testing.assert_allclose(a, b, rtol=1e-9, atol=0.)
                print(len(rows), 'lines,', a.shape[1]-1, 'levels, table', table,
                      'max relative error', np.abs(a/b-1.).max())
        resonance = h*c*1e9/sample().cr.energy[1]
        for wavelength, intensity in [(100., 1.), (resonance, .001), (resonance, 1e6)]:
            a, b = [laser(wavelength, intensity, device) for device in (gpu, None)]
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-26)
        print('Laser ionization, pumping and saturation passed')
    finally:
        gpu.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=int, required=True)
    compare(parser.parse_args().adapter)
