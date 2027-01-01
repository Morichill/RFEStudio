"""Periodic complex envelope of an equally spaced VNA band, without DC extrapolation."""
import numpy as np


MAX_NFFT = 131_072
CHANNELS = ('S11','S21','S12','S22')
TIME_COLUMNS = ('time_s','envelope_re','envelope_im','magnitude')
GATE_COLUMNS = ('frequency_hz','original_re','original_im','gated_re','gated_im')


def _frequency_step(frequency):
    """Reject sweeps needing interpolation, including slowly accumulated drift."""
    if not 4<=len(frequency)<=100_000:
        raise ValueError('Для временного отклика требуется от 4 до 100 000 частот.')
    if not np.isfinite(frequency).all() or frequency[0]<0 or np.any(frequency[1:]<=frequency[:-1]):
        raise ValueError('Для временного отклика нужны возрастающие неотрицательные частоты.')
    span = frequency[-1]-frequency[0]
    df = span/(len(frequency)-1)
    tolerance = min(1.e-4*df,max(1.e-8*df,8*np.finfo(float).eps*frequency[-1]))
    ideal = np.linspace(frequency[0],frequency[-1],len(frequency))
    if np.max(np.abs(frequency-ideal))>tolerance:
        raise ValueError('Для временного отклика нужна равномерная сетка частот. Проверьте шаг развёртки.')
    return float(df)


def bandpass_response(frequency,matrix,options):
    """Use f_start as the carrier. A forward delay has exp(-iωτ) in S.

    Shift the first measured frequency to bin zero. The inverse DFT sign
    places a delayed arrival at positive time. Its on-grid amplitude is
    independent of both zero padding and the window's coherent gain.
    """
    if not isinstance(options,dict) or set(options)-{'channel','window','padding'}:
        raise ValueError('Проверьте параметры временного отклика.')
    channel = options.get('channel','S11')
    window = options.get('window','hann')
    padding = options.get('padding',1)
    if frequency.ndim!=1 or matrix.shape[1:] not in ((1,1),(2,2)):
        raise ValueError('Ожидается частотная сетка и полная матрица S для одного или двух портов.')
    if channel not in CHANNELS or (matrix.shape[1]==1 and channel!='S11'):
        raise ValueError('Выберите канал временного отклика, доступный в файле. Для одного порта нужен S11.')
    if window not in ('rect','hann') or type(padding) is not int or padding not in (1,2,4):
        raise ValueError('Выберите окно Hann или прямоугольное и дополнение нулями ×1, ×2 или ×4.')
    n = len(frequency)
    if matrix.shape[0]!=n:
        raise ValueError('Число частот не совпадает с числом матриц S.')
    df = _frequency_step(frequency)
    nfft = n*padding
    if nfft>MAX_NFFT:
        raise ValueError('Более 131 072 временных отсчётов. Уменьшите дополнение нулями.')
    period = 1./df
    dt = period/nfft
    if not np.isfinite(period) or dt<=0:
        raise ValueError('Шаг частоты вне численного диапазона для временного отклика.')
    trace = matrix[:,int(channel[1])-1,int(channel[2])-1]
    if window=='hann':
        weights = np.hanning(n)
        weights[0] = weights[-1] = 0.
        trace = trace*weights
        weight_sum = weights.sum()
        # With only four samples the two central weights form a two-tap box.
        first_null = period*min(.5,2./(n-1))
    else:
        weight_sum = n
        first_null = period/n
    with np.errstate(over='ignore',invalid='ignore'):
        envelope = np.fft.ifft(trace,n=nfft)*(nfft/weight_sum)
        magnitude = np.abs(envelope)
    if not np.isfinite(magnitude).all():
        raise ValueError('Временной отклик вне численного диапазона.')
    times = np.arange(nfft)*dt
    peak = int(np.argmax(magnitude))
    return dict(channel=channel,window=window,padding=padding,columns=TIME_COLUMNS,
                rows=list(zip(times,envelope.real,envelope.imag,magnitude)),nfft=nfft,
                df_hz=df,span_hz=float(frequency[-1]-frequency[0]),start_hz=float(frequency[0]),
                dt_s=dt,period_s=period,first_null_s=first_null,
                peak_time_s=float(times[peak]) if magnitude[peak]>0 else None,
                peak_magnitude=float(magnitude[peak]))


def gated_response(frequency,matrix,time_domain,gate):
    """Transform one unwindowed S channel back to frequency after time gating."""
    if not isinstance(gate,dict) or set(gate)!={'start_ns','stop_ns','taper_ns'}:
        raise ValueError('Укажите начало, конец и ширину края временного окна.')
    keys=('start_ns','stop_ns','taper_ns')
    if any(type(gate[key]) not in (int,float) or not np.isfinite(gate[key]) for key in keys):
        raise ValueError('Границы временного окна должны быть конечными числами.')
    nfft=time_domain['nfft']
    dt=time_domain['dt_s']
    period=time_domain['period_s']
    start,stop,taper=[gate[key]*1.e-9 for key in keys]
    eps=16*np.finfo(float).eps*period
    if not 0<=start<min(stop,period) or stop>period+eps or not 0<=taper<=(stop-start)/2+eps:
        raise ValueError('Временное окно должно лежать в одном периоде. Два края должны помещаться в его ширину.')
    stop=min(stop,period)
    taper=min(taper,(stop-start)/2)
    time=np.arange(nfft)*dt
    distance=np.minimum(time-start,stop-time)
    if taper:
        weight=np.sin((np.pi/2)*np.clip(distance/taper,0,1))**2
    else:
        weight=(time>=start-eps)&(time<stop-eps)
    if not np.any(weight):
        raise ValueError('В окно не попал ни один отсчёт. Увеличьте ширину или дополнение нулями.')
    channel=time_domain['channel']
    original=matrix[:,int(channel[1])-1,int(channel[2])-1]
    with np.errstate(over='ignore',invalid='ignore'):
        envelope=np.fft.ifft(original,n=nfft)
        filtered=np.fft.fft(envelope*weight)[:len(original)]
    if not np.isfinite(filtered).all():
        raise ValueError('Результат временного окна вне численного диапазона.')
    return dict(channel=channel,columns=GATE_COLUMNS,
                rows=list(zip(frequency,original.real,original.imag,filtered.real,filtered.imag)),
                start_ns=start*1.e9,stop_ns=stop*1.e9,taper_ns=taper*1.e9,
                nfft=nfft,samples=int(np.count_nonzero(weight)))
