"""One-frequency complex near fields, measured with serial PyMeep.

The optical stack, mesh, passive materials and pulse follow solver._point.
The empty-cell Fourier amplitude sets the common scale for all six components.
See docs/Nearfield.md for conventions and the limits of this normalization.
"""
import math

import solver

MAX_PIXELS = 160_000
_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def _slice(spec, options):
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("Задайте параметры среза поля.")
    if not solver._periodic(spec):
        return "Z", 0.
    plane = options.get("plane", "XZ")
    position = options.get("position", 0)
    if not isinstance(plane, str) or plane.upper() not in ("XY", "XZ", "YZ"):
        raise ValueError("Выберите плоскость XY, XZ или YZ.")
    plane = plane.upper()
    if plane == "XY":
        lo, hi = -spec["r"], solver._depth(spec) + spec["t"]
    else:
        hi = spec["py" if plane == "XZ" else "px"]/2
        lo = -hi
    if type(position) not in (int, float) or not lo <= position <= hi:
        raise ValueError(f"Для {plane} укажите координату от {lo:g} до {hi:g} нм.")
    return plane, float(position)


def pixel_bound(spec, options):
    """Upper bound before DFT endpoint cropping. Does not import PyMeep."""
    # The server also calls this on a project before material sampling.
    dx = solver._number(spec.get("dx"), "Шаг сетки")
    for key in ("r", "t"):
        solver._number(spec.get(key), "Отступ экрана")
    for layer in spec["layers"]:
        solver._number(layer.get("thickness"), "Толщина слоя")
    if solver._periodic(spec):
        for key in ("px", "py"):
            solver._number(spec.get(key), "Период")
    plane, _ = _slice(spec, options)
    z = math.ceil((spec["r"]+solver._depth(spec)+spec["t"])/dx) + 3
    if plane == "Z":
        return z
    x, y = (round(spec[k]/dx)+2 for k in ("px", "py"))
    return {"XY": x*y, "XZ": x*z, "YZ": y*z}[plane]


def _validate(spec, options):
    notes = solver.validate(spec)
    if len(spec["wavelengths"]) != 1:
        raise ValueError("Для карты поля задайте одну длину волны.")
    if any(layer.get("incoherent") for layer in spec["layers"]):
        raise ValueError("Чтобы вычислить комплексное поле, отключите усреднение фазы.")
    size = pixel_bound(spec, options)
    if size > MAX_PIXELS:
        raise ValueError(f"Для среза требуется до {size} узлов. Предел {MAX_PIXELS}. "
                         "Увеличьте шаг сетки или выберите другую плоскость.")
    nz = solver._cells_z(spec)
    cells = nz
    if solver._periodic(spec):
        cells *= round(spec["px"]/spec["dx"])*round(spec["py"]/spec["dx"])
    if cells > 10_000_000 or solver._depth(spec)/spec["dx"] > 150_000:
        raise ValueError("Превышен предел размера области Meep. Увеличьте шаг сетки.")
    return notes


def _readout(sim, monitor, axes, spec, z_front):
    """Return actual voxel centres, discarding the DFT interpolation halo.

    Meep orders dimensions by X, Y, Z. The UI needs row-major (v, u).
    Periodic boundaries use one half-open period to avoid repeating edge data.
    """
    import numpy as np
    metadata = sim.get_array_metadata(dft_cell=monitor)
    coords, indices, shape = [], [], []
    eps = 1e-6*spec["dx"]
    for axis in axes:
        raw = np.asarray(metadata["XYZ".index(axis)], dtype=float)
        shape.append(len(raw))
        if axis == "Z":
            x = (raw-z_front)*1000
            keep = ((x >= -spec["r"]-eps) &
                    (x <= solver._depth(spec)+spec["t"]+eps))
        else:
            x = raw*1000
            p = spec["p"+axis.lower()]
            keep = (x >= -p/2-eps) & (x < p/2-eps)
        if not np.any(keep):
            raise ArithmeticError(f"Сетка среза по {axis} пуста. Проверьте шаг сетки.")
        indices.append(np.flatnonzero(keep))
        coords.append(np.round(x[keep], 10))
    if len(coords) == 1:
        coords.append(np.array([0.]))
    u, v = coords
    if len(u)*len(v) > MAX_PIXELS:
        raise ValueError("Слишком много узлов на карте поля. Увеличьте шаг сетки.")
    index = np.ix_(*indices)

    def read(component):
        raw = np.asarray(sim.get_dft_array(monitor, component, 0))
        # Some PyMeep versions return scalar zero for absent components.
        if raw.ndim == 0 and raw.item() == 0:
            return np.zeros(len(u)*len(v), dtype=complex)
        if raw.shape != tuple(shape):
            raise ArithmeticError("Meep вернул разные размеры поля и координат.")
        arr = np.asarray(raw[index].T, dtype=complex).ravel()
        if not np.isfinite(arr).all():
            raise ArithmeticError("Поле расходится. Проверьте материалы, PML и шаг сетки.")
        return arr
    return u, v, read


def _phase_at_r(sim, probe, component, z_r):
    """Use a short longitudinal monitor, never a zero-dimensional DFT.

    A single-point DFT in Meep 1.29 can return a partial Yee interpolation
    weight, even zero. The transversal field is uniform in the empty cell.
    """
    import numpy as np
    z = np.asarray(sim.get_array_metadata(dft_cell=probe)[2])
    field = sim.get_dft_array(probe, component, 0).reshape(-1, len(z)).mean(axis=0)
    if not z[0] <= z_r <= z[-1] or not np.isfinite(field).all():
        raise ArithmeticError("Не удалось определить фазу падающей волны на экране R.")
    value = np.interp(z_r, z, field)
    if not np.isfinite(value) or abs(value) <= 1e-24:
        raise ArithmeticError("Опорная волна близка к нулю. Проверьте сетку и PML.")
    return value/abs(value)


def solve(spec, options, report):
    """Return complex E/E0 and Z0 H/E0, in row-major order flat[j*nu+i].

    spec contains one wavelength in nm. report(percent, message) may raise
    to cancel either run. Both Meep simulations are always released.
    """
    notes = _validate(spec, options)
    plane, position = _slice(spec, options)
    try:
        import numpy as np
        import meep as mp
        if not hasattr(mp, "Simulation"):
            raise ImportError("meep.Simulation")
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Карта поля требует PyMeep в Linux. {exc}") from exc
    mp.verbosity(0)
    periodic = plane != "Z"
    pol = spec.get("pol", "Ex")
    # In 1-D PyMeep represents Ex,Hy. Rotate both vectors by +90° for Ey.
    source = mp.Ex if not periodic or pol == "Ex" else mp.Ey
    measured = [getattr(mp, c) for c in _COMPONENTS] if periodic else [mp.Ex, mp.Hy]
    wave = spec["wavelengths"][0]/1000
    f = 1/wave
    dx = spec["dx"]/1000
    r, t, pad, pml = (spec[k]/1000 for k in ("r", "t", "pad", "pml"))
    sz = solver._cells_z(spec)/(1/dx)
    sx, sy = (spec["px"]/1000, spec["py"]/1000) if periodic else (0, 0)
    shift = (.5 - (pml + 2*pad + r - sz/2)/dx) % 1
    z_source = -sz/2 + pml + pad + dx*shift
    z_r = z_source + pad
    z_front = z_r + r
    height = r + solver._depth(spec)/1000 + t
    mid = z_r + height/2
    pos = position/1000
    center, size = {
        "Z": ((0, 0, mid), (0, 0, height)),
        "XY": ((0, 0, z_front+pos), (sx, sy, 0)),
        "XZ": ((0, pos, mid), (sx, 0, height)),
        "YZ": ((pos, 0, mid), (0, sy, height)),
    }[plane]
    transit = sum(max(1, layer["nk"][0][0])*layer["thickness"]/1000
                  for layer in spec["layers"]) + 3*pad + r + t
    tail = spec.get("decay", 24)*wave
    duration = 16*wave + transit + tail
    check_time = duration-min(.25*tail, 4*wave)
    checkpoint = None

    def experiment(empty):
        nonlocal checkpoint
        label = "Опорная волна в воздухе" if empty else "Поле в структуре"
        start = 0 if empty else 48
        report(start, label)
        src = mp.Source(mp.GaussianSource(f, fwidth=.5*f, cutoff=4),
                        component=source, center=mp.Vector3(z=z_source),
                        size=mp.Vector3(sx, sy))
        geometry = [] if empty else solver._geometry(mp, spec, 0, z_front)
        # No mirror reduction: it changes signs of vector components.
        opts = dict(dimensions=3, k_point=mp.Vector3()) if periodic else dict(dimensions=1)
        sim = mp.Simulation(cell_size=mp.Vector3(sx, sy, sz), resolution=1/dx,
                            Courant=solver._courant(spec, 0), geometry=geometry,
                            sources=[src], boundary_layers=[mp.PML(pml, direction=mp.Z)],
                            **opts)
        try:
            monitor = sim.add_dft_fields([source] if empty else measured, f, 0, 1,
                center=mp.Vector3(*center), size=mp.Vector3(*size), decimation_factor=1)
            if empty:
                probe = sim.add_dft_fields([source], f, 0, 1,
                    center=mp.Vector3(z=z_r), size=mp.Vector3(2*dx if periodic else 0, 0, 2*dx),
                    decimation_factor=1)

            def tick(current):
                nonlocal checkpoint
                when = current.meep_time()
                if not empty and checkpoint is None and when >= check_time:
                    _, _, read = _readout(current, monitor, plane, spec, z_front)
                    checkpoint = read(source)
                report(start + min(47, int(47*when/duration)), label)

            sim.run(mp.at_every(wave/2, tick), until=duration)
            u, v, read = _readout(sim, monitor, plane, spec, z_front)
            if empty:
                amplitude = np.abs(read(source))
                mean = float(amplitude.mean())
                if not math.isfinite(mean) or mean <= 1e-24:
                    raise ArithmeticError("Нулевая амплитуда в пустой ячейке. Проверьте источник.")
                ripple = float(np.max(np.abs(amplitude/mean-1)))
                phase = _phase_at_r(sim, probe, source, z_r)
                return u, v, complex(mean*phase), ripple
            return u, v, {c: read(c) for c in measured}
        finally:
            sim.reset_meep()

    ref_u, ref_v, ref, ripple = experiment(True)
    u, v, data = experiment(False)
    if not np.array_equal(ref_u, u) or not np.array_equal(ref_v, v):
        raise ArithmeticError("Опорная и рабочая сетки Meep различаются.")
    if ripple > .003:
        notes.append(f"Неоднородность амплитуды в пустой ячейке {100*ripple:.3g} %. "
                     "Увеличьте PML и время затухания.")
    report(96, "Нормировка комплексного поля")
    change = None
    if checkpoint is not None:
        change = float(np.max(np.abs(data[source]-checkpoint)) /
                       max(abs(ref), np.max(np.abs(data[source]))))
        if change > .003:
            notes.append(f"Изменение {pol} к концу расчёта {100*change:.3g} %. "
                         "Увеличьте число периодов затухания.")
    fields = {}
    intensity = np.zeros(len(u)*len(v))
    if periodic:
        by_name = {c: data[getattr(mp, c)] for c in _COMPONENTS}
    elif pol == "Ex":
        by_name = {"Ex": data[mp.Ex], "Hy": data[mp.Hy]}
    else:
        by_name = {"Ey": data[mp.Ex], "Hx": -data[mp.Hy]}
    for c in _COMPONENTS:
        if c in by_name:
            a = by_name[c]/ref
            if c.startswith("E"):
                intensity += np.abs(a)**2
            if not np.isfinite(a).all() or not np.isfinite(intensity).all():
                raise ArithmeticError("Амплитуда поля вне диапазона. Проверьте параметры расчёта.")
            fields[c] = dict(re=a.real.tolist(), im=a.imag.tolist())
        else:
            fields[c] = dict(re=[0.]*len(intensity), im=[0.]*len(intensity))
    j, i = divmod(int(np.argmax(intensity)), len(u))
    result = dict(plane=plane, position=position, wavelength=spec["wavelengths"][0], pol=pol,
                  u=u.tolist(), v=v.tolist(), nu=len(u), nv=len(v), fields=fields,
                  intensity=intensity.tolist(),
                  reference=dict(re=ref.real, im=ref.imag, z=-spec["r"],
                                 amplitude=abs(ref), ripple=ripple),
                  maximum=dict(value=float(intensity[j*len(u)+i]), u=float(u[i]), v=float(v[j])),
                  tailChange=change, warnings=notes, meep=getattr(mp, "__version__", "unknown"))
    report(100, "Карта поля готова")
    return result
