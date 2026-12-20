"""Continuation on the same octree between non-overlapping exposures."""
import numpy as np


def restart(gas):
    """Reset only per-shot diagnostics. Retain gas, particles, CR and mesh."""
    cloud = gas.cloud
    if cloud.maxwell is not None:
        cloud.maxwell.restart()
    gas.incoming_J = gas.area @ (gas.u+.5*gas.mass*gas.speed**2)
    gas.supplied = (gas.area @ gas.mass)/gas.grid.area
    gas.lost = gas.substeps = gas.limited = 0
    gas.stiff = gas.underresolved = False
    for a in (gas.absorbed,gas.reflected,gas.injected,gas.escaped,gas.radiation):
        a.fill(0.)
    gas.log,gas.charge_log = [],[]
    gas.peaks,gas.max_z = gas.values(),gas.mean.copy()
    if gas.cr is not None:
        gas.cr.history,gas.cr.light_history = [],[]
        gas.cr.events.fill(0.)
        gas.cr.electron_J = 0.
    cloud.incoming = cloud.mom[:,0].sum()
    cloud.total = cloud.out = cloud.energy = cloud.collisions = cloud.elapsed = 0.
    cloud.drag_heat = cloud.drag_impulse = cloud.limited = 0
    cloud.history = []
    cloud.surface.fill(0.)
    cloud.pop.deposit.fill(0.)
    cloud.pop.paths = []
    cloud.pop.samples,cloud.pop.every = 0,1
    cloud.pop.hits = cloud.pop.peak_field = cloud.pop.peak_B = 0


def snapshot(gas, t):
    cloud = gas.cloud
    return [t*1e9,gas.area@gas.mass*1e15,cloud.mom[:,0].sum()*1e15,
            cloud.surface[:,0].sum()*1e15,gas.ne.max(),gas.temp.max()]


def advance(gas, spectrum, cfg, ambient, report, target=None):
    """Advance on a physical regrid clock independent of time-step subdivision."""
    duration = cfg['gap_ns']*1e-9
    ticks,substeps = schedule(cfg)
    n = ticks*substeps
    trace = [snapshot(gas,0.)]
    zeros = np.zeros(gas.nr)
    escaped = 0.
    if n:
        dt = duration/n
        gas.grid.idle = True
        for i in range(n):
            def progress():
                report(99.,f'Пауза между импульсами · {i+1}/{n}')
            progress()
            spectrum.progress = progress
            if gas.mass.any():
                present = zeros>0 if target is None else target[0]
                _,qg,out,down,_ = spectrum.exchange(gas,zeros+ambient,zeros,dt,present)
                gas.eh += qg
                if gas.cr is not None:
                    gas.eh += spectrum.decay
                gas.radiation += qg
                if target is not None:
                    target[1][:] *= np.exp(-dt/(cfg['relax_ns']*1e-9))
                    target[1][:] += down*gas.grid.area
                    target[2][:] += down*gas.grid.area
                escaped += (out.sum()+(down.sum() if target is None else 0.))*gas.grid.area
            gas.step(zeros,zeros,dt)
            if cfg.get('pic_heat'):
                q = gas.cloud.maxwell.absorb(target[0] if target is not None else zeros)
                if target is not None:
                    target[1][:] += q
                    target[2][:] += q
            if (i+1)%substeps==0:
                gas.grid.adapt(gas,scheduled=True)
            if (i+1)%max(1,(n+127)//128)==0 or i+1==n:
                trace.append(snapshot(gas,(i+1)*dt))
        gas.grid.idle = False
    return trace,escaped


def schedule(cfg):
    gap = cfg['gap_ns']
    step = cfg.get('gap_step_ns',.01)
    ticks = max(1,int(np.ceil(gap/cfg.get('regrid_ns', .01)-1e-12)))
    return ticks,int(np.ceil(gap/(ticks*step)))
