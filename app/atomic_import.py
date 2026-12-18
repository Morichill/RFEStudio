"""Offline NIST ASD Lines, CHIANTI 8+ and ADAS ADF11 ACD import. No path or URL access."""
import csv
import hashlib
import io
import math
import re
from fractions import Fraction

import numpy as np
from scipy.constants import Rydberg, h, c, k


TEMPERATURE = np.geomspace(1e2, 1e8, 25)


def clean(s):
    return str(s or '').strip().removeprefix('=').strip('" ').strip('[]() ').replace('−', '-')


def number(s):
    v = float(clean(s).replace('D', 'E'))
    if not math.isfinite(v):
        raise ValueError('Нечисловое значение.')
    return v


def weight(j):
    x = 2*Fraction(clean(j))+1
    if x.denominator != 1 or not 1 <= x <= 1000:
        raise ValueError('Недопустимое J.')
    return int(x)


def nist(text, charge):
    text = text.lstrip('\ufeff').strip()
    head = text.partition('\n')[0]
    reader = csv.DictReader(io.StringIO(text), delimiter=max(',;\t', key=head.count))
    fields = {s.strip().lower().replace('−', '-').replace(' ', '').replace('^', ''): s for s in reader.fieldnames or []}
    def field(*keys):
        return next((fields[key] for key in keys if key in fields), None)
    lo, hi, a = field('ei(cm-1)'), field('ek(cm-1)'), field('aki(s-1)', 'aki(1/s)')
    gi, gk = field('gi', 'g_i'), field('gk', 'g_k')
    ji, jk = field('ji', 'j_i'), field('jk', 'j_k')
    if not (lo and hi and a and ((gi and gk) or (ji and jk))):
        raise ValueError('NIST ASD Lines требует Ei, Ek в см⁻¹, Aki в с⁻¹ и пару gi, gk или J_i, J_k.')
    species = set()
    for record in reader:
        if field('sp_num') and clean(record.get(field('sp_num'))):
            if int(clean(record[field('sp_num')])) != charge+1:
                raise ValueError('Стадия спектра в NIST отличается от выбранного заряда.')
        species.add(tuple(clean(record.get(field(key))) for key in ('element', 'spectrum')))
        if len(species) > 1:
            raise ValueError('Экспортируйте один спектр NIST за раз.')
        try:
            weights = ([number(record[gi]), number(record[gk])] if gi and gk and clean(record[gi]) and clean(record[gk])
                       else [weight(record[ji]), weight(record[jk])])
            yield [number(record[lo]), number(record[hi]), *weights, number(record[a]), charge], None, False
        except (ValueError, KeyError, ZeroDivisionError, OverflowError):
            yield None


def lines(text):
    for line in io.StringIO(text.lstrip('\ufeff')):
        if line.strip() == '-1':
            break
        if line.strip():
            yield line.rstrip('\r\n')


def strengths(text, selected):
    """Descale electron collision strengths of Burgess-Tully types 1–4."""
    result = {}
    records = lines(text)
    for line in records:
        data = line.split()
        x, y = next(records, ''), next(records, '')
        if len(data) != 8 or not y:
            raise ValueError('Ожидаются тройки строк CHIANTI .scups.')
        key = int(data[0]), int(data[1])
        kind = int(data[6])
        if key not in selected or kind not in (1, 2, 3, 4):
            continue
        delta, n, scale = number(data[2]), int(data[5]), number(data[7])
        xx, yy = (np.array([number(v) for v in s.split()]) for s in (x, y))
        if (not 2 <= n <= 1024 or len(xx) != n or len(yy) != n or np.any(np.diff(xx) <= 0)
                or delta <= 0 or scale <= 0 or (kind in (1, 4) and scale <= 1)):
            raise ValueError('Неверные узлы или масштаб .scups.')
        t = k*TEMPERATURE/(h*c*Rydberg*delta)
        u = 1.-np.log(scale)/np.log(t+scale) if kind in (1, 4) else t/(t+scale)
        value = np.interp(u, xx, yy)
        if kind == 1:
            value *= np.log(t+np.e)
        elif kind == 3:
            value /= t+1.
        elif kind == 4:
            value *= np.log(t+scale)
        if np.any(~np.isfinite(value)) or np.any((value < 0) | (value > 1e4)):
            raise ValueError('Значения Υ из .scups за пределами 0–10⁴.')
        result[key] = value.tolist()
    return result


def chianti(files, charge):
    levels = {}
    for line in lines(files['elvlc']):
        idx, g = int(line[:7]), weight(line[52:57])
        energy = number(line[57:72])
        theory = energy < 0.
        if theory:
            energy = number(line[72:87])
        if idx in levels or energy < 0:
            raise ValueError('Проверьте индексы и энергии .elvlc.')
        levels[idx] = (energy, g, theory)
    rows = []
    for line in lines(files['wgfa']):
        i, j = int(line[:5]), int(line[5:10])
        wavelength, rate = number(line[10:25]), number(line[40:55])
        if not wavelength or i not in levels or j not in levels:
            rows.append(None)
            continue
        lo, gl, tl = levels[i]
        hi, gu, tu = levels[j]
        rows.append(([lo, hi, gl, gu, rate, charge], (i, j), tl or tu or wavelength < 0))
    ups = strengths(files.get('scups', ''), {x[1] for x in rows if x})
    for item in rows:
        yield (item[0], ups.get(item[1]), item[2]) if item else None


def preview(data):
    inputs, charge = data.get('files'), data.get('charge')
    if (not isinstance(inputs, list) or not 1 <= len(inputs) <= 3 or type(charge) is not int
            or not 0 <= charge <= 3):
        raise ValueError('Выберите файлы одного иона и заряд 0–3.')
    files, names, digests = {}, set(), {}
    for item in inputs:
        if not isinstance(item, dict) or not all(isinstance(item.get(s), str) for s in ('name', 'text')):
            raise ValueError('Требуются текстовые файлы.')
        stem, _, ext = item['name'].lower().rpartition('.')
        names.add(stem)
        files[ext] = item['text']
        digests[ext] = hashlib.sha256(item['text'].encode()).hexdigest()
    if len(names) != 1 or len(files) != len(inputs) or sum(map(len, files.values())) > 16*2**20:
        raise ValueError('Нужны разные расширения, одно имя и до 16 МиБ текста.')
    if set(files) == {'dat'}:
        from adas import parse
        return dict(adas=parse(inputs[0]['name'], files['dat'], digests['dat']))
    if len(files) == 1 and set(files) <= {'csv', 'tsv', 'txt'}:
        source = 'NIST ASD'
        raw = nist(next(iter(files.values())), charge)
    elif set(files) in ({'elvlc', 'wgfa'}, {'elvlc', 'wgfa', 'scups'}):
        source = 'CHIANTI'
        ion = re.fullmatch(r'[a-z]{1,2}_(\d+)', names.pop())
        if ion and int(ion[1]) != charge+1:
            raise ValueError('Стадия иона CHIANTI должна равняться заряду плюс один.')
        raw = chianti(files, charge)
    else:
        raise ValueError('Выберите CSV/TSV NIST либо .elvlc и .wgfa одного иона CHIANTI, при наличии добавьте .scups.')
    result, skipped = [], 0
    for item in raw:
        if item:
            row, ups, theory = item
            lo, hi, gl, gu, a, _ = row
            if (0 <= lo < hi <= 1e8 and 100 <= hi-lo <= 1e7 and 0 < a <= 1e15
                    and all(1 <= g <= 1000 and int(g) == g for g in (gl, gu))):
                result.append(dict(row=row, ups=ups, theory=theory))
                if len(result) > 20000:
                    raise ValueError('Более 20 000 переходов. Ограничьте экспорт одним диапазоном.')
                continue
        skipped += 1
    if not result:
        raise ValueError('Нет пригодных переходов. Проверьте единицы, энергии, A и веса уровней.')
    return dict(source=source, sha256=digests, rows=result, skipped=skipped, temperature=TEMPERATURE.tolist())
