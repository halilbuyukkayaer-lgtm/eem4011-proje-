"""Eksik/bozuk dakikaları ayır ve QRS biçimini aynı kayıt içinde karşılaştır.

Önceki sonuçlar korunur. Kalite sınırları keşif amaçlıdır; tanı eşiği değildir.
Dakikalar bağımsız kişi sayılmadığı için A/N karşılaştırması kayıt medyanıyladır.
"""
from pathlib import Path
import csv
import os
from collections import Counter, defaultdict
import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('APNEA_DATA_DIR', 'data'))
quality = list(csv.DictReader((ROOT / 'denemeler/12_dakika_kalite_denetimi.csv').open()))
shape = {(r['record'], r['minute']): r for r in csv.DictReader(
    (ROOT / 'denemeler/14_qrs_bicim_ozellikleri.csv').open())}
signal_lengths = {record: wfdb.rdheader(str(DATA / record)).sig_len
                  for record in {r['record'] for r in quality}}

clean = []
reason_counts = Counter()
for row in quality:
    minute = int(row['minute'])
    key = row['record'], row['minute']
    reasons = []
    if signal_lengths[row['record']] < (minute + 1) * 6000:
        reasons.append('eksik_son_dakika')
    if row['old_valid'] == '0':
        reasons.append('yetersiz_gecerli_rr')
    if row['unchanged_flag'] == '1':
        reasons.append('sabit_sinyal_1s')
    if row['low_amplitude_flag'] == '1':
        reasons.append('dusuk_genlik')
    if row['rr_rejection_flag'] == '1':
        reasons.append('rr_reddi_yuzde20')
    if row['peak_count_flag'] == '1':
        reasons.append('tepe_sayisi_40_200_disi')
    for reason in reasons:
        reason_counts[reason] += 1
    s = shape[key]
    row.update({'label': s['label'], 'person_group': s['person_group'],
                'quality_status': 'temiz' if not reasons else 'dislanan',
                'quality_reasons': ';'.join(reasons)})
    if not reasons:
        clean.append((row, s))

dest = ROOT / 'denemeler/17_dakika_kalite_karari.csv'
with dest.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(quality[0]))
    writer.writeheader()
    writer.writerows(quality)

features = ('qrs_area_median_mv_s', 'qrs_up_slope_median_mv_s',
            'qrs_down_slope_median_mv_s', 'r_amp_median_mv',
            'r_amp_iqr_mv', 'qrs_template_corr_median')
by_record = defaultdict(lambda: defaultdict(list))
record_person = {}
for row, s in clean:
    record_person[row['record']] = row['person_group']
    for feature in features:
        v = float(s[feature])
        if np.isfinite(v):
            by_record[row['record']][row['label'], feature].append(v)

# Her kayıt ve özellik için A/N medyanı; en az 5 temiz dakika her sınıfta.
paired = []
for record, groups in sorted(by_record.items()):
    for feature in features:
        a = groups['A', feature]
        n = groups['N', feature]
        if len(a) >= 5 and len(n) >= 5:
            am, nm = float(np.median(a)), float(np.median(n))
            paired.append({'record': record, 'person_group': record_person[record],
                           'feature': feature,
                           'A_minutes': len(a), 'N_minutes': len(n),
                           'A_median': am, 'N_median': nm,
                           'A_minus_N': am - nm})

paired_path = ROOT / 'denemeler/17_ayni_kayit_A_N_bicim.csv'
with paired_path.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(paired[0]))
    writer.writeheader()
    writer.writerows(paired)

print('Toplam dakika:', len(quality))
print('Temiz dakika:', len(clean), dict(Counter(row['label'] for row, _ in clean)))
print('Dışlanan dakika:', len(quality) - len(clean),
      dict(Counter(row['label'] for row in quality if row['quality_status'] == 'dislanan')))
print('Dışlama nedenleri (bir dakika birden fazla nedene sahip olabilir):')
for reason, count in sorted(reason_counts.items()):
    print(f'  {reason}: {count}')
print('Aynı kayıtta A ve N karşılaştırması:')
for feature in features:
    deltas = np.array([r['A_minus_N'] for r in paired if r['feature'] == feature])
    per_person = defaultdict(list)
    for r in paired:
        if r['feature'] == feature:
            per_person[r['person_group']].append(r['A_minus_N'])
    person_deltas = np.array([np.median(v) for v in per_person.values()])
    print(f'  {feature}: kayıt={len(deltas)}, kişi grubu={len(person_deltas)}, '
          f'kişide A>N={int((person_deltas>0).sum())}, '
          f'A<N={int((person_deltas<0).sum())}, '
          f'kişi medyan farkı={np.median(person_deltas):.4f}')
print(dest)
print(paired_path)
