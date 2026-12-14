"""Etiket kullanmadan dakika sinyal kalitesi adaylarını işaretle.

İşaretler otomatik dışlama kararı değildir; amaç bozuk örnekleri görmektir.
Mevcut 5–20 Hz süzgeç ve tepe bulucuyu aynen kullanır.
"""
from pathlib import Path
import csv
import os
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('APNEA_DATA_DIR', 'data'))
records = [r['record'] for r in csv.DictReader(
    (ROOT / 'veri/03_kayit_kisi_gruplari.csv').open())]
b, a = butter(2, [5, 20], btype='bandpass', fs=100)

def tepe_bul(s):
    y = s - np.median(s)
    if abs(np.percentile(y, .5)) > np.percentile(y, 99.5):
        y = -y
    return find_peaks(y, distance=30, height=.5 * np.percentile(y, 99))[0]

def longest_unchanged(x):
    equal = np.diff(x) == 0
    if not equal.any():
        return 0.0
    edges = np.diff(np.r_[False, equal, False].astype(int))
    return float(np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) / 100)

rows = []
for j, record in enumerate(records, 1):
    x = wfdb.rdrecord(str(DATA / record)).p_signal[:, 0]
    n = len(wfdb.rdann(str(DATA / record), 'apn').sample)
    s = filtfilt(b, a, x)
    pk = tepe_bul(s)
    rr = np.diff(pk) / 100
    rr_minute = pk[1:] // 6000
    local = []
    for minute in range(n):
        raw = x[minute * 6000:(minute + 1) * 6000]
        peaks = pk[(pk >= minute * 6000) & (pk < (minute + 1) * 6000)]
        r = rr[rr_minute == minute]
        valid = (r >= .3) & (r <= 2.0)
        local.append({'record': record, 'minute': minute,
                      'raw_p2p_mv': float(np.ptp(raw)),
                      'unchanged_run_s': longest_unchanged(raw),
                      'peak_count': len(peaks), 'rr_count': len(r),
                      'rr_valid_count': int(valid.sum()),
                      'rr_rejected_fraction': float(1 - valid.mean()) if len(r) else 1.0,
                      'old_valid': int(valid.sum() >= 30)})
    rec_median = float(np.median([r['raw_p2p_mv'] for r in local]))
    for row in local:
        row['p2p_over_record_median'] = row['raw_p2p_mv'] / rec_median if rec_median > 0 else np.nan
        # Yalnız inceleme adayları: kesin klinik kalite sınırı değildir.
        row['low_amplitude_flag'] = int(row['p2p_over_record_median'] < .1)
        row['unchanged_flag'] = int(row['unchanged_run_s'] >= 1)
        row['peak_count_flag'] = int(not (40 <= row['peak_count'] <= 200))
        row['rr_rejection_flag'] = int(row['rr_rejected_fraction'] > .2)
    rows.extend(local)
    print(f'[{j:02d}/{len(records)}] {record}', flush=True)

out = ROOT / 'denemeler/12_dakika_kalite_denetimi.csv'
with out.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

flags = ('low_amplitude_flag', 'unchanged_flag', 'peak_count_flag', 'rr_rejection_flag')
print('Dakika:', len(rows))
print('Eski kurala göre geçersiz:', sum(not r['old_valid'] for r in rows))
for key in flags:
    count = sum(r[key] for r in rows)
    hidden = sum(r[key] and r['old_valid'] for r in rows)
    print(f'{key}: {count}; eski kurala göre geçerli kalan: {hidden}')
flag_any = sum(any(r[k] for k in flags) for r in rows)
hidden_any = sum(r['old_valid'] and any(r[k] for k in flags) for r in rows)
print(f'En az bir işaret: {flag_any}; eski kurala göre geçerli kalan: {hidden_any}')
print(out)

# Her işaret için en uç örneğin tam dakikasını görselleştir.
choices = [
    ('sabit', max(rows, key=lambda r: r['unchanged_run_s'])),
    ('eski_gecerli_ama_sabit', max((r for r in rows if r['old_valid']),
                                  key=lambda r: r['unchanged_run_s'])),
    ('dusuk_genlik', min(rows, key=lambda r: r['p2p_over_record_median'])),
    ('rr_reddi', max(rows, key=lambda r: r['rr_rejected_fraction'] if r['old_valid'] else -1)),
]
for kind, row in choices:
    rec, minute = row['record'], row['minute']
    x = wfdb.rdrecord(str(DATA / rec)).p_signal[minute * 6000:(minute + 1) * 6000, 0]
    s = filtfilt(b, a, x)
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    time = np.arange(len(x)) / 100
    ax[0].plot(time, x, linewidth=.6)
    ax[1].plot(time, s, linewidth=.6)
    ax[0].set_ylabel('Ham EKG (mV)')
    ax[1].set_ylabel('Süzülmüş EKG (mV)')
    ax[1].set_xlabel('Dakika içindeki zaman (s)')
    fig.suptitle(f'{rec}, dakika {minute}: {kind}; eski geçerli={bool(row["old_valid"])}')
    fig.tight_layout()
    png = ROOT / f'denemeler/12_{kind}_{rec}_{minute}.png'
    fig.savefig(png, dpi=130)
    plt.close(fig)
    print(png)
