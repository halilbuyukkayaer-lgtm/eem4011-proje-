"""Keşif: önceden yazılmış kalite maskesinde temel 4 ve +6 QRS kıyası."""
from pathlib import Path
import csv
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
quality = {(r['record'], r['minute']): r['quality_status'] for r in csv.DictReader(
    (ROOT / 'denemeler/17_dakika_kalite_karari.csv').open())}
shape = {(r['record'], r['minute']): r for r in csv.DictReader(
    (ROOT / 'denemeler/14_qrs_bicim_ozellikleri.csv').open())}
base = [r for r in csv.DictReader((ROOT / 'veri/04_asama3_dakika_ozellikleri.csv').open())
        if r['pipeline'] == 'suz' and quality[(r['record'], r['minute'])] == 'temiz']
fold_map = {int(r['person_group']): int(r['fold']) for r in csv.DictReader(
    (ROOT / 'veri/06_kisi_katlari.csv').open())}
base_keys = ('mean_rr_ms', 'rmssd_ms', 'r_amplitude_std', 'sdnn_ms')
shape_keys = ('qrs_area_median_mv_s', 'qrs_up_slope_median_mv_s',
              'qrs_down_slope_median_mv_s', 'r_amp_median_mv',
              'r_amp_iqr_mv', 'qrs_template_corr_median')
X = np.array([[float(r[k]) for k in base_keys] +
              [float(shape[(r['record'], r['minute'])][k]) for k in shape_keys]
              for r in base])
assert np.isfinite(X).all() and len(X) == 16313
y = np.array([r['label'] == 'A' for r in base])
g = np.array([int(r['person_group']) for r in base])
fold = np.array([fold_map[z] for z in g])

def predict(x):
    p = np.zeros(len(y), dtype=bool)
    for f in range(1, 6):
        tr, te = fold != f, fold == f
        assert not (set(g[tr]) & set(g[te]))
        model = Pipeline([('scale', StandardScaler()),
                          ('lr', LogisticRegression(max_iter=1000,
                                                    class_weight='balanced'))])
        model.fit(x[tr], y[tr])
        p[te] = model.predict(x[te])
    return p

old, new = predict(X[:, :4]), predict(X)
out = {'minutes': len(y), 'excluded_from_all': 16579-len(y),
       'base4_BA': float(balanced_accuracy_score(y, old)),
       'base4_F1': float(f1_score(y, old)),
       'base4_plus6_BA': float(balanced_accuracy_score(y, new)),
       'base4_plus6_F1': float(f1_score(y, new)),
       'note': 'Keşif deneyi; önceki sonuçlar görüldükten sonra yapıldı. '
               'Kalite sınırları bağımsız veride doğrulanmadı.'}
dest = ROOT / 'denemeler/18_temiz_dakikalarda_model_sonuc.json'
dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=2))
