"""Analyse Touchstone S data, reference planes, resonances and bandpass echoes."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

# 100 000 frequencies × 9 full-precision RI values fit after re-export.
MAX_BYTES = 24*2**20
MAX_POINTS = 100_000
MAX_FIT_POINTS = 20_001
DIAGNOSTIC_TOLERANCE = 1.e-9
PORT_EPS = 64*np.finfo(float).eps
FREQUENCY_UNITS = {'hz':1.,'khz':1.e3,'mhz':1.e6,'ghz':1.e9}


def option_line(line):
    unit,form,reference = 'ghz','ma',[50.]
    seen = set()
    category = None
    tokens = iter(line[1:].lower().split())
    for token in tokens:
        if token in FREQUENCY_UNITS:
            category,unit = 'unit',token
        elif token in ('ri','ma','db'):
            category,form = 'format',token
        elif token=='s':
            category = 'parameter'
        elif token=='r':
            category = 'reference'
            reference = [float(next(tokens,'nan'))]
        elif category=='reference':
            reference.append(float(token))
            if next(tokens,None) is not None:
                raise ValueError('Список опорных сопротивлений должен завершать строку настроек.')
            break
        else:
            raise ValueError('Поддерживаются только комплексные S-параметры Touchstone.')
        if category in seen:
            raise ValueError('Повтор параметра в строке настроек Touchstone.')
        seen.add(category)
    if any(not math.isfinite(value) or value<=0 for value in reference):
        raise ValueError('Опорное сопротивление должно быть положительным и конечным.')
    return unit,form,reference


def parse_touchstone(text,filename):
    """Return frequencies in Hz, S[point, output, input], and real Z0 in ohms."""
    suffix = Path(filename).suffix.lower()
    ports = {'.s1p':1,'.s2p':2}.get(suffix)
    if ports is None and suffix!='.ts':
        raise ValueError('Выберите файл .s1p, .s2p или .ts.')
    if len(text)>MAX_BYTES or (not text.isascii() and len(text.encode('utf-8'))>MAX_BYTES):
        raise ValueError('Файл Touchstone превышает 24 МиБ.')
    options = None
    version = None
    order,declared_points = '21_12',None
    references = None
    section = 'header'
    seen = set()
    data = []
    for number,raw in enumerate(text.removeprefix('\ufeff').splitlines(),1):
        line = raw.split('!',1)[0].strip()
        if not line:
            continue
        if section=='information' and line.lower()!='[end information]':
            continue
        if section=='end':
            raise ValueError('Обнаружены данные после [End].')
        if line.startswith('#'):
            if options is not None or data or section!='header':
                raise ValueError('Строка настроек должна предшествовать данным.')
            options = option_line(line)
            continue
        if line.startswith('['):
            keyword,separator,value = line[1:].partition(']')
            keyword,value = keyword.lower(),value.strip()
            if not separator or keyword in seen:
                raise ValueError(f'Некорректное или повторное ключевое слово Touchstone в строке {number}.')
            seen.add(keyword)
            if keyword=='version' and value in ('2.0','2.1') and options is None:
                version = value
            elif version is None:
                raise ValueError('Для ключевых слов требуется Touchstone 2.0 или 2.1.')
            elif keyword=='number of ports' and section=='header':
                count = int(value)
                if count not in (1,2) or ports not in (None,count):
                    raise ValueError('Поддерживаются один или два порта. Проверьте расширение файла.')
                ports = count
            elif keyword=='number of frequencies' and section=='header':
                declared_points = int(value)
            elif keyword=='two-port data order' and section=='header' and value in ('21_12','12_21'):
                order = value
            elif keyword=='reference' and section=='header':
                references = value.split()
            elif keyword=='matrix format' and section=='header' and value.lower()=='full':
                pass
            elif keyword=='begin information' and section=='header' and not value:
                section = 'information'
            elif keyword=='end information' and section=='information' and not value:
                section = 'header'
            elif keyword=='network data' and section=='header' and not value and options is not None:
                section = 'network'
            elif keyword=='end' and section=='network' and not value:
                section = 'end'
            else:
                raise ValueError(f'Неподдерживаемое ключевое слово или значение в строке {number}: [{keyword}].')
            continue
        if version and section=='header' and references is not None and ports and len(references)<ports:
            references.extend(line.split())
            continue
        tokens = line.split()
        if ports is None and not version:
            ports = {3:1,9:2}.get(len(tokens))
        if options is None or ports is None or (version and section!='network'):
            raise ValueError(f'Неполный заголовок Touchstone перед строкой {number}.')
        width = 1+2*ports**2
        if not version and len(tokens)!=width:
            raise ValueError(f'Ожидается {width} значений S-данных Touchstone 1.x в строке {number}.')
        data.extend(tokens)
        if len(data)>MAX_POINTS*width:
            raise ValueError('Допустимо не более 100 000 частот.')
    if not data or not ports:
        raise ValueError('В файле отсутствуют S-данные.')
    if version and (section!='end' or declared_points is None or 'number of ports' not in seen or
                    (ports==2 and 'two-port data order' not in seen)):
        raise ValueError('В заголовке Touchstone 2.x не хватает обязательных полей или [End].')
    width = 1+2*ports**2
    if len(data)%width or (declared_points is not None and declared_points!=len(data)//width):
        raise ValueError('Число записей не соответствует формату Touchstone.')
    unit,form,z0 = options
    if version and len(z0)!=1:
        raise ValueError('В Touchstone 2.x отдельные сопротивления портов задаются через [Reference].')
    reference = np.array(references if references is not None else z0*ports if len(z0)==1 else z0,dtype=float)
    raw = np.array(data,dtype=float).reshape(-1,width)
    with np.errstate(over='ignore',invalid='ignore'):
        frequency = raw[:,0]*FREQUENCY_UNITS[unit]
        pairs = raw[:,1:].reshape(-1,ports**2,2)
        x,y = pairs.transpose(2,0,1)
        if form=='ri':
            # Assign the Cartesian components separately to preserve signed
            # zeros on the branch cut of the wrapped phase.
            values = np.empty(x.shape,dtype=np.complex128)
            values.real,values.imag = x,y
        else:
            if form=='ma' and np.any(x<0):
                raise ValueError('Модуль S в формате MA должен быть неотрицательным.')
            amplitude = np.power(10.,x/20.) if form=='db' else x
            values = amplitude*np.exp(1j*np.deg2rad(y))
    if (len(reference)!=ports or not np.isfinite(reference).all() or np.any(reference<=0) or
            not np.isfinite(raw).all() or not np.isfinite(frequency).all() or not np.isfinite(values).all() or
            frequency[0]<0 or np.any(frequency[1:]<=frequency[:-1])):
        raise ValueError('Проверьте конечность данных, опорные сопротивления и возрастание частот.')
    matrix = values.reshape(-1,ports,ports)
    if ports==2 and order=='21_12':
        matrix = matrix.transpose(0,2,1)
    return frequency,matrix,reference


def _per_port(options,key,ports,default):
    """A missing field leaves the corresponding operation disabled."""
    values = options.get(key,[default]*ports)
    if not isinstance(values,(list,tuple)) or not ports<=len(values)<=2:
        raise ValueError('Для каждого порта требуется отдельное значение задержки или сопротивления.')
    # A .ts file need not reveal its port count until the header is read.
    if ports==1 and len(values)==2 and values[1]!=default:
        raise ValueError('В файле один порт. Очистите параметры второго порта.')
    for value in values:
        if value is None and default is None:
            continue
        if type(value) not in (int,float) or not -sys.float_info.max<=value<=sys.float_info.max:
            raise ValueError('Укажите конечные числовые параметры портов.')
    return values[:ports]


def renormalize(frequency,matrix,old,new):
    """Change real reference impedances by transforming both power waves.

    a'=(A+B S)a, b'=(B+A S)a. Solving on the right avoids forming the
    impedance matrix, which need not exist for a perfectly transmitting line.
    """
    if np.array_equal(old,new):
        return matrix
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
        scale = np.sqrt(old)/np.sqrt(new)
        a = (scale+1/scale)/2
        b = (scale-1/scale)/2
    if not np.isfinite(a).all() or np.any(a<=np.abs(b)):
        raise ValueError('Отношение опорных сопротивлений слишком велико для перенормировки.')
    # Bound temporary matrix storage independently of the length of the sweep.
    result = np.empty(matrix.shape,dtype=np.complex128)
    for start in range(0,len(matrix),8192):
        chunk = slice(start,start+8192)
        with np.errstate(over='ignore',invalid='ignore'):
            incoming = np.diag(a)+b[:,None]*matrix[chunk]
            outgoing = np.diag(b)+a[:,None]*matrix[chunk]
        if not (np.isfinite(incoming).all() and np.isfinite(outgoing).all()):
            raise ValueError('Амплитуды при перенормировке вне численного диапазона.')
        try:
            singular = np.linalg.svd(incoming,compute_uv=False)
            # Include A in the scale to detect cancellation for a one-port.
            bad = singular[:,-1]<=PORT_EPS*np.maximum(a.max(),singular[:,0])
            if np.any(bad):
                f = frequency[start+np.flatnonzero(bad)[0]]
                raise ValueError(f'Вырожденная перенормировка на {f:.12g} Гц. Проверьте Z₀ и данные S.')
            result[chunk] = np.linalg.solve(incoming.swapaxes(1,2),outgoing.swapaxes(1,2)).swapaxes(1,2)
        except np.linalg.LinAlgError as exc:
            raise ValueError('Не удалось устойчиво перенормировать S-матрицу.') from exc
    if not np.isfinite(result).all():
        raise ValueError('Амплитуды при перенормировке вне численного диапазона.')
    return result


def calibrate(frequency,matrix,reference,options):
    """Remove matched lossless delays in the original basis, then change Z₀."""
    if options is None:
        return matrix,reference,None
    if not isinstance(options,dict) or set(options)-{'delay_ns','z0_ohm'}:
        raise ValueError('Проверьте параметры переноса плоскостей и перенормировки портов.')
    ports = len(reference)
    delays = np.asarray(_per_port(options,'delay_ns',ports,0.),dtype=float)
    targets = _per_port(options,'z0_ohm',ports,None)
    new = np.array([z if v is None else v for z,v in zip(reference,targets)],dtype=float)
    if np.any(new<=0):
        raise ValueError('Новое опорное сопротивление должно быть положительным.')
    if np.any(delays):
        # With the VNA convention a forward delay contributes exp(-iωτ).
        # Reflection crosses one section twice, transmission crosses both.
        with np.errstate(over='ignore',invalid='ignore'):
            cycles = (frequency[:,None]*1.e-9)*delays
        if not np.isfinite(cycles).all() or np.any(np.abs(cycles)>=1/PORT_EPS):
            raise ValueError('Задержка слишком велика для точного расчёта фазы в этой полосе.')
        advance = np.exp(2j*np.pi*(cycles-np.rint(cycles)))
        with np.errstate(over='ignore',invalid='ignore'):
            matrix = advance[:,:,None]*matrix*advance[:,None,:]
        if not np.isfinite(matrix).all():
            raise ValueError('Амплитуды после переноса плоскостей вне численного диапазона.')
    corrected = renormalize(frequency,matrix,reference,new)
    return corrected,new,dict(original_z0_ohm=reference.tolist(),delay_ns=delays.tolist(),z0_ohm=new.tolist())


def input_metrics(reflection,z0):
    """Port 1 with all other ports terminated in their current references."""
    magnitude = np.abs(reflection)
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
        impedance = z0*((1+reflection)/(1-reflection))
        vswr = (1+magnitude)/(1-magnitude)
    good = (np.abs(1-reflection)>PORT_EPS)&np.isfinite(impedance)
    standing = magnitude<1-PORT_EPS
    def values(array,valid):
        return np.where(valid,array,None).tolist()
    return values(impedance.real,good),values(impedance.imag,good),values(vswr,standing)


def fit_resonance(frequency,trace,delay_s=0.,hanger=False):
    """Fit a single complex pole above an affine complex background."""
    from scipy.optimize import least_squares

    if not 9<=len(frequency)<=MAX_FIT_POINTS or frequency[0]<=0:
        raise ValueError('Выделите окно одной моды с 9–20 001 положительными частотами.')
    span = frequency[-1]-frequency[0]
    middle = frequency[0]+span/2
    x = (frequency-middle)/span
    angle = 2*np.pi*delay_s*(frequency-middle)
    if not np.isfinite(angle).all():
        raise ValueError('Задержка вне численного диапазона.')
    y = trace*np.exp(1j*angle)
    amplitude = np.max(np.abs(y))
    if not np.isfinite(amplitude) or amplitude<=0:
        raise ValueError('В окне отсутствует сигнал для подгонки резонанса.')
    y = y/amplitude
    background = np.column_stack((np.ones_like(x),x))
    base = y-background@np.linalg.lstsq(background,y,rcond=None)[0]
    step = np.median(np.diff(x))

    def evaluate(parameters):
        centre,width = parameters
        pole = 1/(1+2j*(x-centre)/width)
        design = np.column_stack((background,pole))
        coeff = np.linalg.lstsq(design,y,rcond=None)[0]
        return coeff,design@coeff-y

    def residual(parameters):
        error = evaluate(parameters)[1]
        return np.r_[error.real,error.imag]

    centre = float(np.clip(x[np.argmax(np.abs(base))],-.44,.44))
    lower = [-.45,max(step/10,1.e-10)]
    upper = [.45,.60]
    fits = [least_squares(residual,(centre,max(lower[1]*2,width)),bounds=(lower,upper),max_nfev=80)
            for width in (.015,.07,.24)]
    best = min(fits,key=lambda fit:fit.cost)
    centre,width = best.x
    coeff,error = evaluate(best.x)
    inside = (x>=centre-width/2)&(x<=centre+width/2)
    if (not best.success or np.linalg.norm(base)<1.e-8*np.sqrt(len(x)) or
            np.linalg.norm(error)>=.65*np.linalg.norm(base) or np.count_nonzero(inside)<3 or
            centre-x[0]<1.5*width or x[-1]-centre<1.5*width):
        raise ValueError('Одиночный резонанс не разрешён. Проверьте окно, шаг, фон и задержку.')
    f0 = middle+centre*span
    linewidth = width*span
    q_loaded = f0/linewidth
    result = dict(f0_hz=f0,fwhm_hz=linewidth,q_loaded=q_loaded,delay_s=delay_s,
                  rms_residual=float(amplitude*np.sqrt(np.mean(np.abs(error)**2))),q_internal=None,q_external=None)
    if hanger:
        baseline = coeff[0]+centre*coeff[1]
        coupling = float((-coeff[2]/baseline).real) if abs(baseline)>1.e-9 else 0.
        if 0.<coupling<1.:
            result.update(q_internal=q_loaded/(1-coupling),q_external=q_loaded/coupling)
        else:
            result['warning'] = 'Подгонка не даёт физического разделения потерь в модели боковой связи.'
    return result


def phase_and_delay(frequency,trace):
    phase = np.angle(trace)
    valid = np.abs(trace)>max(1.e-15,1.e-12*np.max(np.abs(trace)))
    result = [None]*len(trace)
    edges = np.flatnonzero(np.diff(np.r_[False,valid,False]))
    for start,end in edges.reshape(-1,2):
        if end-start>=2:
            values = -np.gradient(np.unwrap(phase[start:end]),frequency[start:end])/(2*np.pi)
            result[start:end] = [float(v) if np.isfinite(v) else None for v in values]
    return [float(v) if ok else None for v,ok in zip(np.rad2deg(phase),valid)],result


def scattering_diagnostics(frequency,matrix):
    """Bounds of 1 - ||S a||² for unit-power coherent inputs in the measured ports."""
    two = matrix.shape[1]==2
    with np.errstate(over='ignore',invalid='ignore'):
        # A singular-value test is valid also for non-normal and nonreciprocal S.
        singular = np.linalg.svd(matrix,compute_uv=False) if two else np.abs(matrix[:,:,0])
        bounds = 1-singular**2
    if not np.isfinite(bounds).all():
        raise ValueError('Мощность в матрице S за пределами численного диапазона.')
    minimum,maximum = bounds[:,0],bounds[:,-1]
    worst,best = int(np.argmin(minimum)),int(np.argmax(maximum))
    violates = minimum < -DIAGNOSTIC_TOLERANCE
    summary = dict(tolerance=DIAGNOSTIC_TOLERANCE,passivity_violations=int(violates.sum()),
                   min_unobserved_power=float(minimum[worst]),min_frequency_hz=float(frequency[worst]),
                   max_unobserved_power=float(maximum[best]),max_frequency_hz=float(frequency[best]),
                   reciprocity_deviations=None,max_reciprocity_error=None,reciprocity_frequency_hz=None,
                   optimum=None)
    if not two:
        empty = [None]*len(frequency)
        return summary,(empty,empty,empty,empty,minimum,maximum,empty,violates.astype(int).tolist(),empty)
    reverse,second = matrix[:,0,1],matrix[:,1,1]
    error = np.abs(reverse-matrix[:,1,0])
    peak = int(np.argmax(error))
    differs = error > DIAGNOSTIC_TOLERANCE
    summary.update(reciprocity_deviations=int(differs.sum()),max_reciprocity_error=float(error[peak]),
                   reciprocity_frequency_hz=float(frequency[peak]))
    if maximum[best]-minimum[best] > DIAGNOSTIC_TOLERANCE:
        # The last row of V^H is the *conjugate* of the optimal input.
        _,_,vh = np.linalg.svd(matrix[best])
        a = vh[-1].conj()
        phase = np.angle(a[1]*a[0].conj(),deg=True) if min(np.abs(a))>1.e-12 else None
        summary['optimum'] = dict(port2_power_share=float(abs(a[1])**2),phase_2_minus_1_deg=phase)
    return summary,(reverse.real,reverse.imag,second.real,second.imag,minimum,maximum,error,
                    violates.astype(int).tolist(),differs.astype(int).tolist())


CSV_COLUMNS = ('frequency_Hz','S11_re','S11_im','S21_re','S21_im','R','T','unobserved_power',
               'S11_phase_deg','S21_phase_deg','S11_delay_s','S21_delay_s',
               'S12_re','S12_im','S22_re','S22_im','min_unobserved_power','max_unobserved_power',
               'reciprocity_error','passivity_violation','reciprocity_deviation',
               'Zin_re_ohm','Zin_im_ohm','VSWR')


def solve(_spec,options,report):
    report(5,'Чтение Touchstone')
    frequency,matrix,reference = parse_touchstone(options['text'],options['filename'])
    ports = len(reference)
    if options.get('calibration') is not None:
        report(15,'Перенос плоскостей и перенормировка портов')
    matrix,reference,correction = calibrate(frequency,matrix,reference,options.get('calibration'))
    reflection = matrix[:,0,0]
    transmission = matrix[:,1,0] if ports==2 else np.zeros_like(reflection)
    gpu_index = options.get('gpu')
    report(30,'Расчёт мощности')
    if gpu_index is None:
        reflected,transmitted = np.abs(reflection)**2,np.abs(transmission)**2
        missing = 1-reflected-transmitted
        device = 'CPU'
    else:
        from particle_gpu import GPU
        gpu = GPU(int(gpu_index),1,rf_rows=len(frequency))
        try:
            packed = np.column_stack((reflection.real,reflection.imag,transmission.real,transmission.imag))
            reflected,transmitted,missing = gpu.run('rf_power',len(frequency),[],[packed],3*len(frequency)).reshape(-1,3).T
            device = gpu.name
        finally:
            gpu.close()
    if not all(np.isfinite(v).all() for v in (reflected,transmitted,missing)):
        raise ValueError('Мощность за пределами численного диапазона.')
    report(45,'Проверка пассивности и взаимности')
    diagnostics,extra = scattering_diagnostics(frequency,matrix)
    phase_r,delay_r = phase_and_delay(frequency,reflection)
    phase_t,delay_t = phase_and_delay(frequency,transmission)
    report(60,'Подгонка резонанса')
    q = None
    fit_error = None
    if options.get('fit'):
        fit = options['fit']
        try:
            if not isinstance(fit,dict):
                raise ValueError('Некорректные настройки подгонки резонанса.')
            channel = fit.get('channel')
            if channel not in ('S11','S21') or (ports==1 and channel=='S21'):
                raise ValueError('Выберите доступный канал для подгонки.')
            low,high,delay = float(fit['min_hz']),float(fit['max_hz']),float(fit.get('delay_s',0.))
            if not all(map(math.isfinite,(low,high,delay))) or not 0<low<high:
                raise ValueError('Проверьте границы окна подгонки и задержку.')
            use = (frequency>=low)&(frequency<=high)
            trace = reflection if channel=='S11' else transmission
            q = fit_resonance(frequency[use],trace[use],delay,channel=='S21' and fit.get('hanger') is True)
            q['channel'] = channel
        except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
            fit_error = str(exc)
    time_domain = time_error = None
    if options.get('time_domain') is not None:
        from rf_time import bandpass_response
        report(80,'Полосное преобразование во временную область')
        try:
            time_domain = bandpass_response(frequency,matrix,options['time_domain'])
        except ValueError as exc:
            # Keep the original sweep usable even if an FFT is not applicable.
            time_error = str(exc)
    time_gate = gate_error = None
    if options.get('time_gate') is not None:
        from rf_time import gated_response
        report(90,'Возврат спектра после временного окна')
        try:
            if time_domain is None:
                raise ValueError('Для временного окна сначала выберите доступный канал и равномерную сетку.')
            time_gate=gated_response(frequency,matrix,time_domain,options['time_gate'])
        except ValueError as exc:
            gate_error=str(exc)
    unknown = [None]*len(frequency)
    backed = ports==1 and options.get('backed') is True
    cells = (frequency,reflection.real,reflection.imag,transmission.real if ports==2 else unknown,
             transmission.imag if ports==2 else unknown,reflected,transmitted if ports==2 or backed else unknown,
             missing,phase_r,phase_t,delay_r,delay_t,*extra,*input_metrics(reflection,reference[0]))
    return dict(columns=CSV_COLUMNS,rows=list(zip(*cells)),ports=ports,z0_ohm=reference,device=device,
                backed=backed,negative_balance_points=int(np.count_nonzero(missing < -DIAGNOSTIC_TOLERANCE)),
                diagnostics=diagnostics,fit=q,fit_error=fit_error,calibration=correction,
                time_domain=time_domain,time_error=time_error,time_gate=time_gate,gate_error=gate_error)


def touchstone_text(result,suffix):
    """Serialize a solved trace as RI, preserving binary64 and the complete S."""
    ports,z = result['ports'],result['z0_ohm']
    v2 = suffix.lower()=='.ts'
    if not v2 and suffix.lower()!=f'.s{ports}p':
        raise ValueError(f'Выберите расширение .s{ports}p или .ts для экспорта.')
    if not v2 and z[0]!=z[-1]:
        raise ValueError('Для разных опорных сопротивлений выберите .ts (Touchstone 2.0).')

    def numbers(values):
        return ' '.join(format(v,'.17g') for v in values)

    lines = ['! RFE Studio | power waves | real references in ohms']
    correction = result.get('calibration')
    if correction:
        lines += ['! Original reference Ohm '+numbers(correction['original_z0_ohm']),
                  '! Applied matched line removal ns '+numbers(correction['delay_ns'])]
    if v2:
        lines.append('[Version] 2.0')
    lines.append(f'# Hz S RI R {z[0]:.17g}')
    rows = result['rows']
    if v2:
        lines.append(f'[Number of Ports] {ports}')
        if ports==2:
            lines.append('[Two-Port Data Order] 21_12')
        lines += [f'[Number of Frequencies] {len(rows)}','[Reference] '+numbers(z),
                  '[Matrix Format] Full','[Network Data]']
    channels = ['S11'] if ports==1 else ['S11','S21','S12','S22']
    labels = ['frequency_Hz']+[s+part for s in channels for part in ('_re','_im')]
    indexes = [result['columns'].index(key) for key in labels]
    lines.extend(numbers(row[i] for i in indexes) for row in rows)
    if v2:
        lines.append('[End]')
    lines.append('')
    text = '\n'.join(lines)
    if len(text)>MAX_BYTES:
        raise ValueError('Для повторного импорта требуется не более 24 МиБ.')
    return text


def _export_csv(path,result):
    rows = result.pop('rows')
    if path:
        with path.open('x',encoding='utf-8-sig',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(result['columns'])
            writer.writerows(rows)
    return len(rows)


def main():
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from capacity import Scheduler,estimate
    from rf_time import CHANNELS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--touchstone',type=Path,help='Export the processed S matrix in Hz RI (.s1p, .s2p, .ts)')
    p.add_argument('--port-delay-ns',type=float,nargs='+',help='One-way matched delay removed per port, ns')
    p.add_argument('--port-z0-ohm',type=float,nargs='+',help='New real reference impedance per port, ohms')
    p.add_argument('--time-channel',choices=CHANNELS,help='Compute the bandpass time-domain envelope')
    p.add_argument('--time-window',choices=('hann','rect'),help='Frequency window, default hann')
    p.add_argument('--time-padding',type=int,choices=(1,2,4),help='Zero padding factor, default 1')
    p.add_argument('--time-csv',type=Path,help='Export time, complex envelope and magnitude')
    p.add_argument('--time-gate',nargs=3,type=float,metavar=('START_NS','STOP_NS','TAPER_NS'),
                   help='Keep one interval in the time response and transform back to frequency')
    p.add_argument('--gate-csv',type=Path,help='Export the original and time-gated S channel')
    p.add_argument('--gpu',type=int)
    p.add_argument('--backed',action='store_true')
    p.add_argument('--fit',choices=('S11','S21'))
    p.add_argument('--window-hz',nargs=2,type=float)
    p.add_argument('--delay-ns',type=float,default=0.,help='Residual delay in the resonance fit only, ns')
    p.add_argument('--hanger',action='store_true')
    args = p.parse_args()
    if bool(args.fit)!=bool(args.window_hz) or (args.hanger and args.fit!='S21'):
        p.error('--fit requires --window-hz, and --hanger requires --fit S21.')
    if not args.time_channel and (args.time_window or args.time_padding or args.time_csv or args.time_gate):
        p.error('Для временного отклика укажите --time-channel.')
    if args.gate_csv and not args.time_gate:
        p.error('Для CSV после временного окна укажите --time-gate.')
    outputs = [path.resolve() for path in (args.csv,args.touchstone,args.time_csv,args.gate_csv) if path]
    if args.file.resolve() in outputs or len(set(outputs))!=len(outputs) or any(path.exists() for path in outputs):
        p.error('Для экспорта выберите разные пути к новым файлам.')
    directories = {path.parent for path in outputs} or {Path(tempfile.gettempdir())}
    reservations = []
    try:
        size = args.file.stat().st_size
        options = dict(filename=args.file.name,gpu=args.gpu,backed=args.backed)
        if args.time_channel:
            options['time_domain'] = dict(channel=args.time_channel,window=args.time_window or 'hann',
                                          padding=args.time_padding or 1)
        if args.time_gate:
            options['time_gate']=dict(zip(('start_ns','stop_ns','taper_ns'),args.time_gate))
        if args.port_delay_ns or args.port_z0_ohm:
            calibration = {}
            if args.port_delay_ns:
                calibration['delay_ns'] = args.port_delay_ns
            if args.port_z0_ohm:
                calibration['z0_ohm'] = args.port_z0_ohm
            options['calibration'] = calibration
        need = estimate('rf_network',dict(options=options),size)
        for directory in directories:
            scheduler = Scheduler(directory)
            _,token = scheduler.check(need,True)
            reservations.append((scheduler,token))
        with args.file.open('rb') as stream:
            raw = stream.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            raise ValueError('Файл Touchstone превышает 24 МиБ.')
        options['text'] = raw.decode('utf-8-sig')
        del raw
        if args.fit:
            options['fit'] = dict(channel=args.fit,min_hz=args.window_hz[0],max_hz=args.window_hz[1],
                                  delay_s=args.delay_ns*1.e-9,hanger=args.hanger)
        result = solve({},options,lambda *_:None)
        del options['text']
        if args.touchstone:
            text = touchstone_text(result,args.touchstone.suffix)
            with args.touchstone.open('x',encoding='ascii',newline='\n') as stream:
                stream.write(text)
        result['points'] = _export_csv(args.csv,result)
        if result['time_domain'] is not None:
            _export_csv(args.time_csv,result['time_domain'])
        if result['time_gate'] is not None:
            _export_csv(args.gate_csv,result['time_gate'])
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()))
        return int(any(result[k] is not None for k in ('fit_error','time_error','gate_error')))
    except (ValueError,OSError) as exc:
        p.error(str(exc))
    finally:
        for scheduler,token in reservations:
            scheduler.release(token)


if __name__=='__main__':
    raise SystemExit(main())
