"""Periodic complex envelope of an equally spaced VNA band, without DC extrapolation."""
import numpy as np


MAX_NFFT = 131_072
CHANNELS = ('S11','S21','S12','S22')
TIME_COLUMNS = ('time_s','envelope_re','envelope_im','magnitude')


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
