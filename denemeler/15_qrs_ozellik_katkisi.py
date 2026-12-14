"""Keşif: mevcut dört özelliğe altı QRS biçim ölçümü eklenince ne oluyor?"""
from pathlib import Path
import csv
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
base = [r for r in csv.DictReader((ROOT / 'veri/04_asama3_dakika_ozellikleri.csv').open())
        if r['pipeline'] == 'suz']
shape = {(r['record'], r['minute']): r for r in csv.DictReader(
    (ROOT / 'denemeler/14_qrs_bicim_ozellikleri.csv').open())}
folds = {int(r['person_group']): int(r['fold']) for r in csv.DictReader(
    (ROOT / 'veri/06_kisi_katlari.csv').open())}
base_keys = ('mean_rr_ms', 'rmssd_ms', 'r_amplitude_std', 'sdnn_ms')
shape_keys = ('qrs_area_median_mv_s', 'qrs_up_slope_median_mv_s',
              'qrs_down_slope_median_mv_s', 'r_amp_median_mv',
              'r_amp_iqr_mv', 'qrs_template_corr_median')
data = []
for r in base:
    s = shape[(r['record'], r['minute'])]
    vals = np.array([float(r[k]) for k in base_keys] +
                    [float(s[k]) for k in shape_keys])
    if np.all(np.isfinite(vals)):
        data.append((r, vals))
X = np.stack([v for _, v in data])
y = np.array([r['label'] == 'A' for r, _ in data])
group = np.array([int(r['person_group']) for r, _ in data])
fold = np.array([folds[g] for g in group])
assert len(data) == 16375

def predict(matrix):
    pred = np.zeros(len(y), dtype=bool)
    for f in range(1, 6):
        train, test = fold != f, fold == f
        assert not (set(group[train]) & set(group[test]))
        model = Pipeline([('scale', StandardScaler()),
                          ('lr', LogisticRegression(max_iter=1000,
                                                    class_weight='balanced'))])
        model.fit(matrix[train], y[train])
        pred[test] = model.predict(matrix[test])
    return pred

old, new = predict(X[:, :4]), predict(X)
people = np.unique(group)
indices = {p: np.flatnonzero(group == p) for p in people}
rng = np.random.default_rng(0)
diffs = []
for _ in range(1000):
    idx = np.concatenate([indices[p] for p in rng.choice(people, len(people), replace=True)])
    diffs.append(balanced_accuracy_score(y[idx], new[idx]) -
                 balanced_accuracy_score(y[idx], old[idx]))
out = {
    'minutes': len(y), 'people': len(people),
    'base4_BA': float(balanced_accuracy_score(y, old)),
    'base4_F1': float(f1_score(y, old)),
    'base4_plus6_shape_BA': float(balanced_accuracy_score(y, new)),
    'base4_plus6_shape_F1': float(f1_score(y, new)),
    'BA_difference_new_minus_old': float(balanced_accuracy_score(y, new) -
                                         balanced_accuracy_score(y, old)),
    'paired_person_bootstrap_difference_CI95': [float(v) for v in np.percentile(diffs, [2.5, 97.5])],
    'note': 'Önceki testler görüldükten sonra tasarlanan keşif karşılaştırması; doğrulayıcı başarı iddiası değildir.'
}
dest = ROOT / 'denemeler/15_qrs_ozellik_katkisi_sonuc.json'
dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=2))
