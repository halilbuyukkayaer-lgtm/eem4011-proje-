"""R tepesini 5–20 Hz'de bul; dalga biçimini 0,5–35 Hz'de ölç.

Bu dosya yalnız özellik çıkarır. Etiketleri özellik seçiminde veya ayarda
kullanmaz; önceki sonuçları değiştirmez. P/T özellikleri bu aşamada yoktur.
"""
from pathlib import Path
import csv
import os
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('APNEA_DATA_DIR', 'data'))
source = list(csv.DictReader((ROOT / 'veri/04_asama3_dakika_ozellikleri.csv').open()))
filtered = [r for r in source if r['pipeline'] == 'suz']
records = list(dict.fromkeys(r['record'] for r in filtered))
b_peak, a_peak = butter(2, [5, 20], btype='bandpass', fs=100)
b_shape, a_shape = butter(2, [.5, 35], btype='bandpass', fs=100)

def find_r(signal):
    y = signal - np.median(signal)
    invert = abs(np.percentile(y, .5)) > np.percentile(y, 99.5)
    if invert:
        y = -y
    return find_peaks(y, distance=30, height=.5 * np.percentile(y, 99))[0], invert

def summarize(beats):
    # Her atım: 23 örnek = R'den 100 ms önce ve 120 ms sonra.
    if len(beats) < 30:
        return [np.nan] * 6
    shapes = np.stack(beats)
    baseline = np.median(shapes[:, :3], axis=1, keepdims=True)
    shapes = shapes - baseline
    amp = shapes[:, 10]
    area = np.trapezoid(np.abs(shapes[:, 3:20]), dx=.01, axis=1)
    # Yerel iniş/çıkış: 100 Hz örnekleme nedeniyle yaklaşık ölçülerdir.
    up = np.max(np.diff(shapes[:, 5:11], axis=1), axis=1) * 100
    down = -np.min(np.diff(shapes[:, 10:16], axis=1), axis=1) * 100
    template = np.median(shapes, axis=0)
    template = template - template.mean()
    centered = shapes - shapes.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(centered, axis=1) * np.linalg.norm(template)
    corr = np.divide(centered @ template, denom,
                     out=np.full(len(beats), np.nan), where=denom > 0)
    return [float(np.median(area)), float(np.median(up)),
            float(np.median(down)), float(np.median(amp)),
            float(np.percentile(amp, 75) - np.percentile(amp, 25)),
            float(np.nanmedian(corr))]

out = []
for j, record in enumerate(records, 1):
    x = wfdb.rdrecord(str(DATA / record)).p_signal[:, 0]
    peak_signal = filtfilt(b_peak, a_peak, x)
    shape_signal = filtfilt(b_shape, a_shape, x)
    pk, invert = find_r(peak_signal)
    if invert:
        shape_signal = -shape_signal
    rr = np.diff(pk) / 100
    beat_minute = pk[1:] // 6000
    record_rows = [r for r in filtered if r['record'] == record]
    for row in record_rows:
        minute = int(row['minute'])
        take = (beat_minute == minute) & (rr >= .3) & (rr <= 2.0)
        beats = []
        for pos in pk[1:][take]:
            # 5–20 Hz R konumunu, geniş bantta en yakın yerel maksimuma hizala.
            if pos < 13 or pos + 16 >= len(x):
                continue
            refined = pos - 3 + int(np.argmax(shape_signal[pos-3:pos+4]))
            segment = shape_signal[refined-10:refined+13]
            if len(segment) == 23 and np.all(np.isfinite(segment)):
                beats.append(segment)
        vals = summarize(beats)
        out.append({'record': record, 'person_group': row['person_group'],
                    'minute': minute, 'label': row['label'],
                    'qrs_beats': len(beats),
                    **dict(zip(('qrs_area_median_mv_s', 'qrs_up_slope_median_mv_s',
                                'qrs_down_slope_median_mv_s', 'r_amp_median_mv',
                                'r_amp_iqr_mv', 'qrs_template_corr_median'), vals))})
    print(f'[{j:02d}/{len(records)}] {record}', flush=True)

dest = ROOT / 'denemeler/14_qrs_bicim_ozellikleri.csv'
with dest.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
print('Dakika:', len(out))
print('Altı biçim özelliği hesaplanabilen:', sum(np.isfinite(r['qrs_area_median_mv_s']) for r in out))
print(dest)
