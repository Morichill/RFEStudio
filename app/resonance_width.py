"""Estimate loaded Q from an isolated peak or dip in a linear power spectrum."""
import argparse
import csv
import math
from pathlib import Path
import sys


def measure(rows, axis, baseline, dip=False):
    if axis not in ('lambda_nm', 'frequency_Hz') or not math.isfinite(baseline) or baseline < 0:
        raise ValueError('Проверьте ось и фон.')
    points = []
    for x, power in rows:
        if len(points) >= 200000:
            raise ValueError('В окне более 200 000 точек. Уменьшите диапазон.')
        if not math.isfinite(x) or x <= 0 or not math.isfinite(power) or power < 0:
            raise ValueError('Ось должна быть положительной, мощность конечной и неотрицательной.')
        freq = 299792458e9/x if axis == 'lambda_nm' else x
        if not math.isfinite(freq):
            raise ValueError('Частота за пределами диапазона.')
        points.append((freq, baseline-power if dip else power-baseline))
    points.sort()
    if len(points) < 5 or any(a[0] == b[0] for a, b in zip(points, points[1:])):
        raise ValueError('Нужно не менее пяти точек с разными частотами.')
    freq, height = zip(*points)
    peak = max(height)
    if peak <= 0 or height.count(peak) != 1:
        raise ValueError('Выберите один разрешённый экстремум над фоном или проверьте режим провала.')
    i = height.index(peak)
    half = peak/2
    above = [j for j, h in enumerate(height) if h >= half]
    a, b = above[0], above[-1]
    if not a or b == len(points)-1:
        raise ValueError('Расширьте диапазон до пересечения половинного уровня с обеих сторон.')
    if len(above) != b-a+1 or any(height[j] > height[j+1] for j in range(a, i)) or any(
            height[j] < height[j+1] for j in range(i, b)):
        raise ValueError('В окне несколько пиков или сильный шум. Выделите изолированную линию.')
    if len(above) < 3:
        raise ValueError('Недостаточно точек на полувысоте. Уменьшите шаг.')

    def cross(j, k):
        return freq[j]+(freq[k]-freq[j])*((half-height[j])/(height[k]-height[j]))

    left, right = cross(a, a-1), cross(b, b+1)
    width = right-left
    step = max(freq[j+1]-freq[j] for j in range(a-1, b+1))
    if width <= 0 or not math.isfinite(freq[i]/width):
        raise ValueError('Ширина вне численного диапазона.')
    return dict(f0_Hz=freq[i], left_Hz=left, right_Hz=right, FWHM_Hz=width,
                Q_loaded=freq[i]/width, max_step_Hz=step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--axis', choices=['lambda_nm', 'frequency_Hz'], default='lambda_nm')
    p.add_argument('--power', default='T')
    p.add_argument('--baseline', required=True, type=float)
    p.add_argument('--dip', action='store_true')
    p.add_argument('--window', nargs=2, type=float, metavar=('LOW', 'HIGH'))
    args = p.parse_args()
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import capacity
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    token = None
    try:
        if args.file.stat().st_size > 16*capacity.MiB:
            raise ValueError('Допускаются файлы размером до 16 МиБ.')
        _, token = scheduler.check(dict(ram=256*capacity.MiB, disk=capacity.MiB, vram=0,
                                        limits=[], kind='resonance'), hold=True)
        with args.file.open(encoding='utf-8-sig', newline='') as f:
            header = f.readline()
            delim = ';' if ';' in header else ','
            if header.count(delim) > 255:
                raise ValueError('Слишком много столбцов.')
            f.seek(0)
            rows = csv.DictReader(f, delimiter=delim)
            if not rows.fieldnames or args.axis == args.power or any(rows.fieldnames.count(k) != 1 for k in (args.axis, args.power)):
                raise ValueError('Проверьте названия и уникальность столбцов оси и мощности.')
            xy = ((float(row[args.axis]), float(row[args.power])) for row in rows)
            if args.window:
                lo, hi = args.window
                xy = ((x, y) for x, y in xy if lo <= x <= hi)
            result = measure(xy, args.axis, args.baseline, args.dip)
    except (KeyError, ValueError, OSError, TypeError, csv.Error) as exc:
        p.error(str(exc))
    finally:
        if token is not None:
            scheduler.release(token)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result), delimiter=';', lineterminator='\n')
    writer.writeheader()
    writer.writerow(result)
    if result['max_step_Hz'] > result['FWHM_Hz']/10:
        print('Грубая сетка. Проверьте Q при уменьшении шага.', file=sys.stderr)


if __name__ == '__main__':
    main()
