"""Özellik çıkarmadan önce R hizalamasını ve QRS parçalarını görsel denetle."""
from pathlib import Path
import csv
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wfdb
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('APNEA_DATA_DIR', 'data'))
quality = {(r['record'], int(r['minute'])): r for r in csv.DictReader(
    (ROOT / 'denemeler/12_dakika_kalite_denetimi.csv').open())}
features = {(r['record'], int(r['minute'])): r for r in csv.DictReader(
    (ROOT / 'denemeler/14_qrs_bicim_ozellikleri.csv').open())}
b_peak, a_peak = butter(2, [5, 20], btype='bandpass', fs=100)
b_shape, a_shape = butter(2, [.5, 35], btype='bandpass', fs=100)

cases = [('c01', 470, 'Kontrol, N'),
         ('a02', 134, 'Apne kaydı, N'),
         ('a02', 32, 'Apne kaydı, A'),
         ('c09', 12, 'Bozuk sinyal örneği, N')]
cache = {}
for rec, minute, title in cases:
    if rec not in cache:
        raw = wfdb.rdrecord(str(DATA / rec)).p_signal[:, 0]
        peak_signal = filtfilt(b_peak, a_peak, raw)
        shape_signal = filtfilt(b_shape, a_shape, raw)
        y = peak_signal - np.median(peak_signal)
        invert = abs(np.percentile(y, .5)) > np.percentile(y, 99.5)
        if invert:
            y = -y
            shape_signal = -shape_signal
        pk = find_peaks(y, distance=30, height=.5 * np.percentile(y, 99))[0]
        cache[rec] = raw, y, shape_signal, pk
    raw, y, shape_signal, pk = cache[rec]
    start, end = minute * 6000, (minute + 1) * 6000
    p = pk[(pk >= start) & (pk < end)]
    rr = np.diff(pk) / 100
    valid_second = pk[1:][(pk[1:] >= start) & (pk[1:] < end) &
                           (rr >= .3) & (rr <= 2.0)]
    beats = []
    for pos in valid_second:
        if pos < 13 or pos + 16 >= len(raw):
            continue
        refined = pos - 3 + int(np.argmax(shape_signal[pos-3:pos+4]))
        segment = shape_signal[refined-10:refined+13]
        if len(segment) == 23 and np.all(np.isfinite(segment)):
            beats.append(segment - np.median(segment[:3]))
    fig, ax = plt.subplots(3, 1, figsize=(13, 9))
    time = np.arange(6000) / 100
    ax[0].plot(time, raw[start:end], lw=.55)
    ax[0].set_ylabel('Ham EKG (mV)')
    ax[1].plot(time, y[start:end], lw=.55)
    ax[1].scatter((p-start)/100, y[p], marker='x', color='red', s=18)
    ax[1].set_ylabel('5–20 Hz (mV)')
    for axis in ax[:2]:
        axis.set_xlim(0, 60)
        axis.set_xlabel('Dakika içindeki zaman (s)')
    tbeat = np.arange(-10, 13) * 10
    if beats:
        arr = np.stack(beats)
        take = np.unique(np.linspace(0, len(arr)-1, min(25, len(arr))).astype(int))
        for segment in arr[take]:
            ax[2].plot(tbeat, segment, color='steelblue', alpha=.24, lw=.8)
        ax[2].plot(tbeat, np.median(arr, axis=0), color='darkred', lw=2,
                   label='Dakika medyanı')
        ax[2].legend(loc='upper right')
    ax[2].axvline(0, color='black', linestyle='--', lw=.8)
    ax[2].set_xlabel('R tepesine göre zaman (ms)')
    ax[2].set_ylabel('0,5–35 Hz biçim (mV)')
    q = quality[(rec, minute)]
    f = features[(rec, minute)]
    fig.suptitle(f'{rec} dakika {minute} — {title}; tepe={len(p)}, '
                 f'biçim atımı={len(beats)}, sabit bölüm={q["unchanged_run_s"]} s, '
                 f'benzerlik={f["qrs_template_corr_median"][:5]}')
    fig.tight_layout()
    out = ROOT / f'denemeler/16_{rec}_{minute}_qrs_kontrol.png'
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(out)
