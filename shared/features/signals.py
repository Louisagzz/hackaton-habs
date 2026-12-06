"""Target-blind, bounded physiological feature primitives (no file discovery)."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import detrend, find_peaks, periodogram, savgol_filter, welch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'starting_notebooks'))
from bdf_loader import uV_to_uS

ELECTRODES = ['Fp1','Fp2','F3','F4','F7','F8','Fz','C3','C4','P3','P4','Pz','O1','O2']
BANDS = {'delta':(1.,4.),'theta':(4.,8.),'alpha':(8.,13.),'beta':(13.,30.),'gamma_low':(30.,45.)}


def sample_window(start_s, end_s, fs, counts):
    """Half-open interval, conservatively bounded by every declared sample limit."""
    if not (np.isfinite(start_s) and np.isfinite(end_s) and np.isfinite(fs)) or fs<=0 or end_s<=start_s:
        raise ValueError('invalid_window')
    valid=min(int(n) for n in counts)
    start=int(math.ceil(start_s*fs-1e-8));end=int(math.ceil(end_s*fs-1e-8))
    if start<0 or end>valid:
        raise ValueError('window_outside_valid_samples')
    if end<=start:
        raise ValueError('empty_window')
    return start,end


def quality(x, digital, low, high):
    x=np.asarray(x,dtype=float);digital=np.asarray(digital)
    finite=np.isfinite(x)
    return {'finite_fraction':float(finite.mean()),'rail_fraction':float(np.mean((digital<=low)|(digital>=high))),
            'flat_fraction':float(np.mean(np.diff(digital)==0)) if len(digital)>1 else 1.,
            'std':float(np.nanstd(x)),'p01':float(np.nanpercentile(x,1)),
            'p99':float(np.nanpercentile(x,99)),'median':float(np.nanmedian(x))}


def usable(q):
    return q['finite_fraction']==1 and q['rail_fraction']<=.01 and q['flat_fraction']<.99 and q['std']>1e-12


def eeg_features(x, fs):
    if len(x)<int(4*fs):
        raise ValueError('insufficient_eeg_duration')
    freq,psd=welch(np.asarray(x,dtype=float),fs=fs,nperseg=int(4*fs),noverlap=int(2*fs),detrend='linear')
    bandpowers={}
    for band,(a,b) in BANDS.items():
        mask=(freq>=a)&(freq<b)
        bandpowers[band]=float(np.trapezoid(psd[mask],freq[mask]))
    total=sum(bandpowers.values())
    result={}
    for band,value in bandpowers.items():
        result['power_'+band]=value
        result['logpower_'+band]=float(np.log(max(value,1e-20)))
        result['relative_'+band]=value/total if total>0 else np.nan
    return result


def temporal_logpowers(x, fs):
    """Half-open 1 s frames over an already QC-approved EEG window."""
    width = int(round(fs))
    n = len(x) // width
    samples = np.asarray(x[:n * width], dtype=float).reshape(n, width)
    freq, psd = periodogram(samples, fs=fs, window='hann', detrend='linear', axis=-1)
    step = freq[1] - freq[0]
    return {band: np.log(np.maximum(psd[:, (freq >= low) & (freq < high)].sum(axis=1) * step, 1e-20))
            for band, (low, high) in BANDS.items()}


def gsr_features(voltage_uv, fs):
    voltage_uv=np.asarray(voltage_uv,dtype=float)
    clipping=float(np.mean((voltage_uv < -2.14e6)|(voltage_uv > 2.00199e6)))
    conductance=uV_to_uS(voltage_uv)
    q={'calibration_clipping_fraction':clipping,'converted_std':float(np.std(conductance))}
    if clipping>.01 or np.std(conductance)<1e-6:
        return {},q,'calibration_clipping' if clipping>.01 else 'flat_conductance'
    t=np.arange(len(conductance))/fs
    window=min(len(conductance)//2*2-1,int(fs*.5)//2*2+1)
    smooth=savgol_filter(conductance,window,2)
    residual=detrend(smooth,type='linear')
    peaks,details=find_peaks(residual,prominence=.02,distance=max(1,int(fs)))
    result={'tonic_median':float(np.median(conductance)),'tonic_iqr':float(np.subtract(*np.percentile(conductance,[75,25]))),
            'trend_uS_s':float(np.polyfit(t,conductance,1)[0]),
            'candidate_peak_count':int(len(peaks)),
            'candidate_peak_prominence_mean':float(np.mean(details['prominences'])) if len(peaks) else 0.}
    return result,q,'ok'


def respiration_features(x, fs):
    x=np.asarray(x,dtype=float);t=np.arange(len(x))/fs
    result={'std':float(np.std(x)),'iqr':float(np.subtract(*np.percentile(x,[75,25]))),
            'robust_amplitude':float(np.subtract(*np.percentile(x,[95,5]))),
            'trend_AU_s':float(np.polyfit(t,x,1)[0])}
    if len(x)/fs<30:
        return result,'too_short_for_frequency'
    freq,psd=welch(x,fs=fs,nperseg=min(len(x),int(fs*30)),detrend='linear')
    mask=(freq>=.08)&(freq<=.7)
    peak=float(freq[mask][np.argmax(psd[mask])])
    concentration=float(np.max(psd[mask])/np.sum(psd[mask])) if psd[mask].sum()>0 else 0.
    if peak*len(x)/fs>=3 and concentration>=.25:
        result.update(dominant_frequency_hz=peak,dominant_frequency_concentration=concentration)
        return result,'spectral_proxy_only_not_validated_breath_rate'
    return result,'insufficient_cycles_or_spectral_concentration'
