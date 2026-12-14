"""Keşif deneyi: mevcut kişi katlarında beş dakikalık bağlam.

Bu deney önceki test sonuçları görüldükten sonra tasarlandığı için doğrulayıcı
bir sonuç olarak yorumlanmamalıdır. Etiketler özellik üretiminde kullanılmaz.
"""
from pathlib import Path
import csv
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ROWS = [r for r in csv.DictReader((ROOT / 'veri/04_asama3_dakika_ozellikleri.csv').open())
        if r['pipeline'] == 'suz']
FOLDS = {int(r['person_group']): int(r['fold']) for r in
         csv.DictReader((ROOT / 'veri/06_kisi_katlari.csv').open())}
KEYS = ('mean_rr_ms', 'rmssd_ms', 'r_amplitude_std', 'sdnn_ms', 'ln_sdnn_rmssd')
for r in ROWS:
    r['minute'] = int(r['minute'])
    r['person_group'] = int(r['person_group'])
    for key in KEYS:
        try:
            r[key] = float(r[key])
        except (ValueError, TypeError):
            r[key] = np.nan

# Yalnız sinyalden çıkarılmış değerlerle, kayıt sınırını aşmadan bağlam oluştur.
# Merkez dakika ve iki taraftaki ikişer dakikanın medyanı kullanılır.
by_record = {}
for r in ROWS:
    by_record.setdefault(r['record'], {})[r['minute']] = r

data = []
for r in ROWS:
    if not all(np.isfinite(r[key]) for key in KEYS):
        continue
    neighbors = [by_record[r['record']].get(m) for m in range(r['minute'] - 2, r['minute'] + 3)]
    context = []
    for key in ('sdnn_ms', 'ln_sdnn_rmssd'):
        vals = [v[key] for v in neighbors if v is not None and np.isfinite(v[key])]
        context.append(float(np.median(vals)))
    data.append((r, context))

# Temel dört özellik aynen kalır; yalnız iki bağlam özelliği eklenir.
X = np.array([[r[k] for k in KEYS[:4]] + context for r, context in data], float)
y = np.array([r['label'] == 'A' for r, _ in data])
groups = np.array([r['person_group'] for r, _ in data])
folds = np.array([FOLDS[g] for g in groups])
pred = np.zeros(len(data), dtype=bool)
for fold in range(1, 6):
    train, test = folds != fold, folds == fold
    assert not (set(groups[train]) & set(groups[test]))
    model = Pipeline([('scale', StandardScaler()),
                      ('lr', LogisticRegression(max_iter=1000, class_weight='balanced'))])
    model.fit(X[train], y[train])
    pred[test] = model.predict(X[test])

tp = int(np.sum(y & pred))
fn = int(np.sum(y & ~pred))
tn = int(np.sum(~y & ~pred))
fp = int(np.sum(~y & pred))
out = {'name': 'Temel 4 + beş dakikalık SDNN ve ln oran medyanı',
       'valid_minutes': len(y), 'excluded_minutes': len(ROWS) - len(y),
       'BA': float(balanced_accuracy_score(y, pred)),
       'F1': float(f1_score(y, pred)),
       'sensitivity': tp / (tp + fn), 'false_alarm_rate': fp / (fp + tn),
       'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp,
       'note': 'Önceki test sonuçları görüldükten sonra tasarlanan keşif deneyi.'}
dest = ROOT / 'denemeler/11_bes_dakika_baglam_sonuc.json'
dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=2))
