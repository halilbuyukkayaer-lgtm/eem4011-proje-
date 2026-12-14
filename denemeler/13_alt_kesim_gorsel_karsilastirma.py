"""Tek bir kontrol kaydında filtre alt sınırı ve R tepelerini görsel karşılaştır.

Bu deneme sınıflandırma başarısına bakmaz; filtre seçimi için test değildir.
"""
from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wfdb
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('APNEA_DATA_DIR', 'data'))
record, minute = 'c01', 470
x = wfdb.rdrecord(str(DATA / record)).p_signal[:, 0]

def peaks(signal):
    y = signal - np.median(signal)
    if abs(np.percentile(y, .5)) > np.percentile(y, 99.5):
        y = -y
    pk = find_peaks(y, distance=30, height=.5 * np.percentile(y, 99))[0]
    return pk, y

signals = [('Ham', x)]
for low, high in [(5, 20), (1, 35), (.5, 35)]:
    b, a = butter(2, [low, high], btype='bandpass', fs=100)
    signals.append((f'{low:g}–{high:g} Hz', filtfilt(b, a, x)))

start, end = minute * 6000, (minute + 1) * 6000
show_start, show_end = start + 1500, start + 2500
fig, axes = plt.subplots(len(signals), 1, figsize=(14, 9), sharex=True)
for ax, (name, signal) in zip(axes, signals):
    pk, y = peaks(signal)
    local = pk[(pk >= start) & (pk < end)]
    shown = pk[(pk >= show_start) & (pk < show_end)]
    t = np.arange(show_start, show_end) / 100 - minute * 60
    ax.plot(t, y[show_start:show_end], lw=.8)
    ax.scatter(shown / 100 - minute * 60, y[shown], marker='x', c='red', s=38)
    ax.set_ylabel('Genlik (mV)')
    ax.set_title(f'{name}: bu dakikada {len(local)} tepe; gösterilen 10 saniyede {len(shown)} tepe')
    print(f'{name}: dakika {minute}: {len(local)} tepe; 15–25 saniye: {len(shown)} tepe')
axes[-1].set_xlabel('Dakika içindeki zaman (s)')
fig.suptitle('c01 kontrol kaydı: aynı sinyal ve aynı tepe bulucu')
fig.tight_layout()
out = ROOT / 'denemeler/13_c01_470_filtre_karsilastirma.png'
fig.savefig(out, dpi=150)
print(out)
