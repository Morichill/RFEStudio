"""Normal-incidence optical FDTD worker for serial PyMeep.

CLI: python solver.py input.json output.json
All input lengths are nm. Rows report power fractions, not percentages.
Each wavelength uses a fresh pair of simulations (air, then sample).
The assigned susceptibility reproduces n+ik at that frequency only.
"""
import json
import math
import os
from pathlib import Path
import sys
import time

SHAPES = ("film", "circle", "square", "ellipse", "sphere", "cone", "pyramid")


def _number(val, field, allow_zero=False):
    if (type(val) not in (int, float) or not math.isfinite(val) or
            val < 0 or (not allow_zero and val == 0)):
        expected = "≥ 0" if allow_zero else "> 0"
        raise ValueError(f"{field} — требуется конечное число {expected}.")
    return val


def _periodic(spec):
    return "bricks" in spec or any(s.get("shape", "film") != "film" for s in spec["layers"])


def _depth(spec):
    return sum(s["thickness"] for s in spec["layers"])


def _cells_z(spec):
    length = _depth(spec) + sum(spec[k] for k in ("r", "t")) + 3*spec["pad"] + 2*spec["pml"]
    return math.ceil(length / spec["dx"] - 1e-10) + 1


def _frame(layer):
    """Local origin (nm) and basis in the right-handed XY plane."""
    if layer.get("shape", "film") == "film":
        return 0., 0., 1., 0.
    cx, cy, angle = (layer.get(key, 0) for key in ("cx", "cy", "angle"))
    if not all(type(v) in (float, int) and math.isfinite(v) for v in (cx, cy, angle)):
        raise ValueError("Центр островка и угол поворота должны быть конечными числами.")
    angle = math.radians(math.remainder(angle, 360))
    c, s = math.cos(angle), math.sin(angle)
    return cx, cy, c if abs(c) > 1e-15 else 0., s if abs(s) > 1e-15 else 0.


def _footprint(layer):
    """Full axis-aligned widths of a rotated finite island, in nm."""
    _, _, c, s = _frame(layer)
    x = layer["x"]
    if layer["shape"] == "ellipse":
        y = layer["y"]
        return math.hypot(x*c, y*s), math.hypot(x*s, y*c)
    if layer["shape"] in ("square", "pyramid"):
        x *= abs(c) + abs(s)
    return x, x


def _mirrored(spec):
    return all(layer.get("shape", "film") == "film" or
               not any(layer.get(key, 0) for key in ("cx", "cy", "angle"))
               for layer in spec["layers"])


def validate(spec):
    """Check a decoded job without importing Meep. Return non-fatal warnings."""
    if not isinstance(spec, dict):
        raise ValueError("Нужен JSON-объект с параметрами расчёта.")
    wl, layers = spec.get("wavelengths"), spec.get("layers")
    if not isinstance(wl, list) or not wl:
        raise ValueError("Пустой диапазон длин волн.")
    if not isinstance(layers, list) or not layers or not all(isinstance(s, dict) for s in layers):
        raise ValueError("Задайте хотя бы один слой.")
    for w in wl:
        _number(w, "Длина волны")
    if spec.get("pol", "Ex") not in ("Ex", "Ey"):
        raise ValueError("Поляризация должна быть Ex или Ey.")
    for key in ("dx", "r", "t", "pad", "pml"):
        _number(spec.get(key), key)
    _number(spec.get("decay", 24), "Число периодов затухания")
    dx, periodic = spec["dx"], _periodic(spec)
    warnings = []
    if min(spec[k] for k in ("pad", "r", "t")) < 2 * dx:
        raise ValueError("Разнесите источник, экраны, PML и границы структуры минимум на 2 шага сетки.")
    if spec["pml"] < 4 * dx:
        raise ValueError("Толщина PML должна составлять хотя бы 4 шага сетки.")
    if spec["pml"] < max(8 * dx, max(wl)/2):
        warnings.append("Тонкий PML. Увеличьте его толщину и сравните спектры.")
    if spec["pad"] < max(wl)/4:
        warnings.append("Малый отступ pad. Проверьте влияние расстояния до источника и PML.")
    if periodic:
        for key in ("px", "py"):
            val = _number(spec.get(key), key)
            if val < 4*dx or abs(val/dx - round(val/dx)) > 1e-6:
                raise ValueError(f"Период {key} должен быть кратным шагу dx и составлять ≥ 4 ячеек.")
        if min(spec["r"], spec["t"]) < max(spec["px"], spec["py"])/2:
            warnings.append("Экраны близки к рельефу. Повторите расчёт при больших отступах R и T.")
    n_min = min(wl) / dx
    lossy = False
    for j, layer in enumerate(layers):
        name = f"Слой {j+1} ({layer.get('name') or 'без названия'})"
        h = _number(layer.get("thickness"), name + ", толщина")
        shape = layer.get("shape", "film")
        if shape not in SHAPES:
            raise ValueError(f"{name} — неизвестная форма.")
        widths = [h]
        if shape != "film":
            x = _number(layer.get("x"), name + ", размер X")
            y = _number(layer.get("y"), name + ", размер Y") if shape == "ellipse" else x
            width, height = _footprint(layer)
            if (abs(layer.get("cx", 0)) + width/2 > spec["px"]/2 + 1e-8 or
                    abs(layer.get("cy", 0)) + height/2 > spec["py"]/2 + 1e-8):
                raise ValueError(f"{name} — островок выходит за пределы периода. Проверьте центр и угол поворота.")
            if shape == "sphere" and not math.isclose(x, h, rel_tol=1e-7):
                raise ValueError(f"{name} — для шара толщина равна диаметру X.")
            widths.extend([x, y])
        if min(widths) < dx:
            raise ValueError(f"{name} — размер меньше шага сетки. Уменьшите dx.")
        if min(widths) < 6*dx:
            warnings.append(f"{name} — менее шести ячеек по толщине или ширине.")
        nk = layer.get("nk")
        if not isinstance(nk, list) or len(nk) != len(wl):
            raise ValueError(f"{name} — нужны пары n, k для каждой длины волны.")
        for w, pair in zip(wl, nk):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"{name}, {w:g} нм — нужна пара n, k.")
            n = _number(pair[0], f"{name}, {w:g} нм, n", True)
            k = _number(pair[1], f"{name}, {w:g} нм, k", True)
            if n == k == 0:
                raise ValueError(f"{name}, {w:g} нм — n и k одновременно равны нулю.")
            n_min = min(n_min, w / (dx * math.hypot(n, k)))
            lossy |= k > 0
    if n_min < 12:
        warnings.append(f"Минимум λ/(|n+ik|·dx) = {n_min:.2f}. Уменьшите dx и проверьте сходимость.")
    if lossy:
        warnings.append("Потери заданы отдельно на каждой частоте. Проверьте сходимость A по шагу сетки.")
    cells = _cells_z(spec)
    if periodic:
        cells *= round(spec["px"]/dx)*round(spec["py"]/dx)
    if cells > 2_000_000:
        warnings.append(f"Расчётная область содержит {cells:,} ячеек до учёта симметрии. Проверьте объём памяти.")
    if _depth(spec) > min(wl)*100:
        warnings.append("Для оптически толстых стёкол FDTD может занять очень много времени. Рассмотрите некогерентный расчёт.")
    return warnings


def _medium(mp, n, k, f):
    """Passive, local single-frequency fit. Vacuum is the background."""
    eps = complex(n, k)**2
    if eps.real >= 1:
        return mp.Medium(epsilon=eps.real, D_conductivity=2*math.pi*f*eps.imag/eps.real)
    # With eps_inf=2, delta >= 1. This avoids negative constant epsilon
    # and excessive Drude damping at Re(eps) just below unity.
    delta = 2 - eps.real
    gamma = f * eps.imag / delta
    fp = math.sqrt(delta*(f*f + gamma*gamma))
    return mp.Medium(epsilon=2, E_susceptibilities=[
        mp.DrudeSusceptibility(frequency=fp, gamma=gamma, sigma=1)
    ])


def _geometry(mp, spec, index, z_front):
    """The source is at negative z. The base of a cone/pyramid is at positive z."""
    if "bricks" in spec:
        import volume
        return volume.geometry(mp,spec,index,z_front)
    f = 1000 / spec["wavelengths"][index]
    z = z_front
    objects = []
    for layer in spec["layers"]:
        h = layer["thickness"]/1000
        shape = layer.get("shape", "film")
        mat = _medium(mp, *layer["nk"][index], f)
        cx, cy, c, s = _frame(layer)
        pos = mp.Vector3(cx/1000, cy/1000, z+h/2)
        def vertex(a, b, depth):
            return mp.Vector3(pos.x + c*a - s*b, pos.y + s*a + c*b, depth)
        x = layer["x"]/1000 if shape != "film" else None
        if shape == "film":
            obj = mp.Block(size=mp.Vector3(mp.inf,mp.inf,h), center=pos, material=mat)
        elif shape == "square":
            obj = mp.Block(size=mp.Vector3(x,x,h), center=pos, material=mat,
                           e1=mp.Vector3(c,s,0), e2=mp.Vector3(-s,c,0))
        elif shape == "circle":
            obj = mp.Cylinder(radius=x/2, height=h, center=pos, material=mat)
        elif shape == "sphere":
            obj = mp.Sphere(radius=x/2, center=pos, material=mat)
        elif shape == "cone":
            obj = mp.Cone(radius=x/2, radius2=0, axis=mp.Vector3(z=-1),
                          height=h, center=pos, material=mat)
        elif shape == "pyramid":
            # Use a non-degenerate square tip, <=0.01 grid cells across.
            tip = min(1e-4*x, 0.01*spec["dx"]/1000)
            p = x/2
            vertices = [vertex(a,b,z+h) for a,b in [(-p,-p),(p,-p),(p,p),(-p,p)]]
            obj = mp.Prism(vertices=vertices, height=h, material=mat, axis=mp.Vector3(z=-1),
                           sidewall_angle=-math.atan((x-tip)/(2*h)))
        elif shape == "ellipse":
            # Polygon sagitta below 0.05 mesh cells along the larger axis.
            y = layer["y"]/1000
            count = 4*max(8, math.ceil(math.pi/4*math.sqrt(5*max(x,y)*1000/spec["dx"])))
            angles = (2*math.pi*j/count for j in range(count))
            vertices = [vertex(x/2*math.cos(a),y/2*math.sin(a),z) for a in angles]
            obj = mp.Prism(vertices=vertices, height=h, material=mat)
        objects.append(obj)
        z += h
    return objects


def _courant(spec, i):
    # Reduce time step for a large plasma frequency or damping rate.
    c = 0.49
    for arr in (spec["media"].values() if "media" in spec else (layer["nk"] for layer in spec["layers"])):
        eps = complex(*arr[i])**2
        if eps.real < 1:
            delta = 2 - eps.real
            fp = math.sqrt(delta * (1+(eps.imag/delta)**2))
            c = min(c, 0.13*spec["wavelengths"][i]/(fp*spec["dx"]))
    return c


def yee_boundary(options):
    """Offsets in fractions of a cell; preserve the historical CAD default."""
    shifts=tuple(options.get(key,0.) for key in ('yee_x','yee_y','yee_z'))
    smooth=options.get('yee_smoothing',False)
    if any(type(v) not in (int,float) or not -.5<=v<=.5 for v in shifts) or type(smooth)!=bool:
        raise ValueError('Сдвиг границы Йи должен лежать от −0,5 до 0,5 ячейки, усреднение задаётся переключателем.')
    return shifts,smooth


def _point(mp, spec, i, update, patch=None, *, fold_reference=False, sample_chunks=None,
           pml_stretch=1., extra_traversal_nm=0., sample_checkpoint=None, reference_cache=None,
           memory_probe=False):
    periodic = _periodic(spec)
    wavelength = spec["wavelengths"][i]
    wave = wavelength / 1000
    f = 1/wave
    dx = spec["dx"]/1000
    r, t, pad, pml = (spec[k]/1000 for k in ("r","t","pad","pml"))
    sz = _cells_z(spec)/(1/dx)
    sx, sy = (spec["px"]/1000, spec["py"]/1000) if periodic else (0,0)
    # Place the first material interface halfway between transverse E planes.
    # This avoids assigning a whole cell of conductivity to an interface.
    # Translate source, sample and both monitors together, preserving r and t.
    shift = (.5 - (pml + 2*pad + r - sz/2)/dx) % 1
    z_source = -sz/2+pml+pad+dx*shift
    z_refl = z_source+pad
    z_front = z_refl+r
    z_trans = z_front+_depth(spec)/1000+t
    cross = mp.Vector3(sx,sy)
    # At normal incidence these scalar planar stacks are polarization-degenerate.
    ex = not periodic or spec.get("pol", "Ex") == "Ex"
    component = mp.Ex if ex else mp.Ey
    options = dict(dimensions=1)
    illum=None
    if "bricks" in spec:
        import volume,cmath
        illum=volume.direction(spec["illum"],wavelength)
        _,smooth=yee_boundary(spec['illum'].get('lab',{}))
        options=dict(dimensions=3,k_point=mp.Vector3(illum['kx'],illum['ky']),force_complex_fields=True,eps_averaging=smooth)
    elif periodic:
        options = dict(dimensions=3, k_point=mp.Vector3())
        # A lateral shift or a tilted island can break either mirror plane.
        if patch is not None:
            # The substrate enters the rear PML. Never wrap it over the source.
            options["ensure_periodicity"] = False
        if patch is None and _mirrored(spec):
            options["symmetries"] = [
                mp.Mirror(mp.X, phase=-1 if ex else 1),
                mp.Mirror(mp.Y, phase=1 if ex else -1)]
    courant = _courant(spec,i)
    def create(geometry,span,layout=None):
        src = mp.Source(mp.GaussianSource(f, fwidth=.5*f, cutoff=4),
                        component=component, center=mp.Vector3(z=z_source), size=span)
        sources=[src]
        if illum:
            def phase(v):
                return cmath.exp(2j*math.pi*(illum['kx']*v.x+illum['ky']*v.y))
            sources=[mp.Source(mp.GaussianSource(f,fwidth=.5*f,cutoff=4),component=axis,center=mp.Vector3(z=z_source),
                        size=span,amp_func=phase,amplitude=amp) for axis,amp in zip((mp.Ex,mp.Ey),illum['currents']) if abs(amp)>1e-12]
        return mp.Simulation(cell_size=mp.Vector3(span.x,span.y,sz), resolution=1/dx,
            Courant=courant, geometry=geometry, sources=sources,
            boundary_layers=[mp.PML(pml,direction=mp.Z,mean_stretch=pml_stretch)],chunk_layout=layout, **options)
    def flux(sim, z,span):
        # No DFT time decimation: avoid spurious residual absorption when
        # subtracting broadband incident fields in a lossless reference.
        port = mp.FluxRegion(center=mp.Vector3(z=z),size=span,direction=mp.Z)
        return sim.add_flux(f,0,1,port,decimation_factor=1)
    # Both simulations run for the same time. Compare the sample's final flux
    # with a probe taken a few periods earlier as a simple tail diagnostic.
    traversal = sum(max(1,layer["nk"][i][0])*layer["thickness"]/1000
                    for layer in spec["layers"]) + 3*pad + r + t + extra_traversal_nm/1000
    tail = spec.get("decay",24)*wave
    run_time = 16*wave+traversal+tail
    if illum:run_time+=(traversal+tail)*(1/math.cos(math.radians(illum["theta"]))-1)
    check_time = run_time-min(tail*.25, 4*wave)
    checkpoint = {}
    def flux_values():
        # A vacuum plane carrying the incident and outgoing waves measures
        # their net flux. The unfolded run subtracts the incident DFT fields.
        reflection=-mp.get_fluxes(front)[0]/inc
        if fold_reference:
            reflection+=1.
        return reflection,mp.get_fluxes(back)[0]/inc_t

    def callback(sim):
        when = sim.meep_time()
        if when >= check_time and not checkpoint and sim is sample:
            checkpoint['R'],checkpoint['T']=flux_values()
        phase = 0 if sim is ref else 1
        update(i,phase,min(when/run_time,1))
    sample = ref = None
    reference_span=cross
    reference_spec=spec
    area_ratio=1
    if fold_reference:
        # Four Yee cells per lateral axis preserve the vacuum lattice and its
        # Bloch wave while leaving the source and both Z planes at the same nodes.
        nx,ny=round(sx/dx),round(sy/dx)
        span=4*dx
        if (illum is None or not spec.get('capture') or spec.get('capture_volume',True)
                or not nx or not ny or nx%4 or ny%4):
            raise ValueError('Свёрнутая опора требует плоских портов и сетки XY, кратной четырём.')
        reference_span=mp.Vector3(span,span)
        period=4*spec['dx']
        reference_spec=dict(spec,px=period,py=period,illum=dict(spec['illum'],px=period,py=period))
        area_ratio=nx*ny//16
    capture = bool(spec.get('capture'))
    if memory_probe and (not fold_reference or not capture):
        raise ValueError('A memory probe requires folded ports.')
    if reference_cache is not None and (not illum or not capture or spec.get('reference_only')):
        raise ValueError('Повторное использование опоры доступно для спектра Флоке.')
    cap = None
    if capture:
        import lab
        cap=lab.Probes(mp,spec,f,z_front,z_refl,z_trans,index=i,
                       capture_volume=spec.get('capture_volume',True))
    cached = None
    if reference_cache is not None:
        key=(sx,sy,sz,dx,f,z_source,z_refl,z_trans,pml,pml_stretch,courant,run_time,fold_reference,
             illum['kx'],illum['ky'],tuple(illum['currents']),smooth)
        if reference_cache.get('key')==key:
            cached=reference_cache['values']
    if memory_probe:
        # The folded vacuum is negligible. Allocate the normal sample fields
        # and DFT buffers, then advance a few steps without reporting a spectrum.
        update(i,0,1)
    elif cached is not None:
        inc,inc_t,data,blank,carrier=cached
        if fold_reference:cap.reference_carrier=carrier
        else:cap.blank=blank
        update(i,0,1)
    else:
        ref = create([],reference_span)
        try:
            update(i,0,0)
            incoming = flux(ref,z_refl,reference_span)
            outgoing = flux(ref,z_trans,reference_span)
            if cap:
                captures=(lab.Probes(mp,reference_spec,f,z_front,z_refl,z_trans,index=i,capture_volume=False)
                          if fold_reference else cap)
                captures.add(ref,False)
            ref.run(mp.at_every(wave/2, callback), until=run_time)
            inc = mp.get_fluxes(incoming)[0]*area_ratio
            inc_t = mp.get_fluxes(outgoing)[0]*area_ratio
            if not all(math.isfinite(p) and p > 0 for p in (inc,inc_t)):
                raise ArithmeticError("Опорная мощность неположительна. Уточните сетку и PML.")
            if spec.get('reference_only'):
                return dict(incident_flux_ratio=float(inc_t/inc)), []
            if cap:
                captures.read(ref,False)
                if fold_reference:
                    cap.use_folded_reference(captures)
            data = None if fold_reference else ref.get_flux_data(incoming)
            if reference_cache is not None:
                reference_cache.update(key=key,values=(inc,inc_t,data,getattr(cap,'blank',None),
                                                       cap.reference_carrier))
        finally:
            ref.reset_meep()
    sample = create(patch(z_front) if patch else _geometry(mp,spec,i,z_front),cross,
                    sample_chunks(z_front) if sample_chunks else None)
    try:
        update(i,1,0)
        front, back = flux(sample,z_refl,cross), flux(sample,z_trans,cross)
        internal = {z: flux(sample,z_front+z/1000,cross) for z in spec.get('diagnostic_flux_nm', ())}
        if not fold_reference:
            sample.load_minus_flux_data(front,data)
        if spec.get('capture'):cap.add(sample,True)
        if memory_probe:
            sample.run(until=8*courant*dx)
            return dict(steps=sample.timestep()), []
        end_time = run_time
        if sample_checkpoint is not None:
            import numpy as np
            from meep.simulation import FluxData

            read_path, write_path, fraction = sample_checkpoint
            start_time = 0.
            if read_path is not None:
                sample.init_sim()
                sample.load_fields(str(read_path), single_parallel_file=False)
                with np.load(read_path.with_suffix('.npz'), allow_pickle=False) as data:
                    sample.load_flux_data(front, FluxData(data['front_e'], data['front_h']))
                    sample.load_flux_data(back, FluxData(data['back_e'], data['back_h']))
                start_time = sample.round_time()
                if not 0 < start_time < check_time:
                    raise ValueError('Контрольная точка находится вне допустимого временного интервала.')
            end_time = (run_time*fraction if write_path is not None else run_time) - start_time
            if end_time <= 0:
                raise ValueError('Конец сегмента предшествует сохранённому шагу.')
        sample.run(mp.at_every(wave/2,callback),until=end_time)
        if sample_checkpoint is not None and write_path is not None:
            sample.dump_fields(str(write_path), single_parallel_file=False)
            front_data, back_data = sample.get_flux_data(front), sample.get_flux_data(back)
            np.savez_compressed(write_path.with_suffix('.npz'), front_e=front_data.E, front_h=front_data.H,
                                back_e=back_data.E, back_h=back_data.H)
            return None, []
        if spec.get('capture'):cap.read(sample,True)
        R,T=flux_values()
        if internal:
            spec['diagnostic_flux'] = [float(mp.get_fluxes(port)[0]/inc) for port in internal.values()]
            spec['incident_flux_ratio'] = float(inc_t/inc)
    finally:
        sample.reset_meep()
    A = 1-R-T
    if not all(map(math.isfinite,(R,T,A))):
        raise ArithmeticError("Поле расходится. Уменьшите dx и проверьте оптические постоянные.")
    warnings = []
    if abs(inc_t/inc-1) > .001:
        warnings.append(f"{wavelength:g} нм — опорные потоки R и T различаются больше чем на 0,1 %. Проверьте сетку и PML.")
    if min(R,T,A) < -0.002 or max(R,T,A) > 1.002:
        warnings.append(f"{wavelength:g} нм — мощность вне физических границ. Проверьте сетку, PML и время.")
    if checkpoint:
        change = max(abs(R-checkpoint["R"]),abs(T-checkpoint["T"]))
        if change > .001:
            warnings.append(f"{wavelength:g} нм — изменение потока к концу расчёта {change:.3g}. Увеличьте время затухания.")
    return dict(wavelength=wavelength,R=float(R),T=float(T),A=float(A)), warnings


def _save(path, state):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    # Windows readers may briefly hold the file open across a WSL mount.
    for attempt in range(10):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.04)


def run(input_path, output_path):
    path = Path(output_path)
    cancel = Path(str(path)+".cancel")
    state = dict(rows=[],warnings=[],error="",done=False,progress=0)
    last = 0
    def update(i, phase, fraction):
        nonlocal last
        now = time.monotonic()
        if fraction != 0 and now-last < .6:
            return
        if cancel.exists():
            raise InterruptedError("Расчёт остановлен.")
        last = now
        state["progress"] = (i+(phase+fraction)/2)/len(spec["wavelengths"])
        state["stage"] = "Опорный расчёт" if phase == 0 else "Образец"
        _save(path,state)
    try:
        spec = json.loads(Path(input_path).read_text(encoding="utf-8-sig"))
        state["warnings"] = validate(spec)
        update(0,0,0)
        try:
            import meep as mp
            mp.verbosity(0)
            if not hasattr(mp,"Simulation"):
                raise ImportError("meep.Simulation")
        except (ImportError,AttributeError,OSError) as exc:
            raise RuntimeError(f"Нужен PyMeep с зависимостями. Ошибка загрузки: {exc}") from exc
        state["meep"] = getattr(mp,"__version__","unknown")
        for i, w in enumerate(spec["wavelengths"]):
            print(f"[{i+1}/{len(spec['wavelengths'])}] {w:g} nm",flush=True)
            row, notes = _point(mp,spec,i,update)
            state["rows"].append(row)
            state["warnings"].extend(notes)
            state["progress"] = (i+1)/len(spec["wavelengths"])
            _save(path,state)
    except Exception as exc:
        state["error"] = str(exc) or type(exc).__name__
    state["done"] = True
    state["stage"] = "Остановлено" if state["error"] else "Готово"
    _save(path,state)
    return 1 if state["error"] else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python solver.py input.json output.json")
    sys.exit(run(*sys.argv[1:]))
