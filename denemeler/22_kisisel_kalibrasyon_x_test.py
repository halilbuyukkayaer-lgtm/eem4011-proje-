"""Keşif: kişisel normal uyku referansına göre sapma özellikleri.

Her kayıtta ilk 10 temiz N dakikası kalibrasyondur. Kalibrasyonun sonuna
kadar olan dakikalar değerlendirilmez. Özellik seti yalnız 34 öğrenme
kaydındaki kişi bazlı beş katlı BA ile seçilir; x01-x35 yalnız son testtir.
"""
from pathlib import Path
import csv
import json
import os

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get(
    "APNEA_DATA_DIR",
    "/home/baris/.codex/.chatgpt-projects/g-p-6abd168410148191a54b53270fa904ff/Apnea Detection/data/source_full",
))
OUT = ROOT / "denemeler/22_kisisel_kalibrasyon_x_test_sonuc.json"
groups = {r["record"]: int(r["person_group"]) for r in csv.DictReader(
    (ROOT / "veri/03_kayit_kisi_gruplari.csv").open())}
learn = list(groups)  # c05 çıkarılmış 34 kayıt, 24 kişi grubu
test = [f"x{i:02d}" for i in range(1, 36)]
b_peak, a_peak = butter(2, [5, 20], btype="bandpass", fs=100)
CALIBRATION_N = 10


def constant_run_seconds(x):
    same = np.diff(x) == 0
    if not same.any():
        return 0.0
    edge = np.diff(np.r_[False, same, False].astype(np.int8))
    return float(np.max(np.flatnonzero(edge == -1)
                        - np.flatnonzero(edge == 1)) / 100)


def record_table(rec):
    raw = wfdb.rdrecord(str(DATA / rec)).p_signal[:, 0].astype(np.float64)
    labels = np.asarray(wfdb.rdann(str(DATA / rec), "apn").symbol)
    signal = filtfilt(b_peak, a_peak, raw)
    centered = signal - np.median(signal)
    if abs(np.percentile(centered, .5)) > np.percentile(centered, 99.5):
        centered = -centered
    peaks = find_peaks(centered, distance=30,
                       height=.5*np.percentile(centered, 99))[0]
    rr = np.diff(peaks)/100
    rr_minute = peaks[1:]//6000
    p2p = np.array([np.ptp(raw[m*6000:min((m+1)*6000, len(raw))])
                    for m in range(len(labels))])
    record_median = np.median(p2p[p2p > 0])
    clean = np.zeros(len(labels), bool)
    base = np.full((len(labels), 4), np.nan)
    for m in range(len(labels)):
        start, end = m*6000, (m+1)*6000
        if end > len(raw):
            continue
        count = int(np.sum((peaks >= start) & (peaks < end)))
        take = rr_minute == m
        r = rr[take]
        valid = (r >= .3) & (r <= 2.0)
        rv = r[valid]
        rejected = 1-valid.mean() if len(r) else 1.0
        clean[m] = (constant_run_seconds(raw[start:end]) < 1
                    and p2p[m]/record_median >= .1
                    and 40 <= count <= 200
                    and valid.sum() >= 30
                    and rejected <= .2)
        if clean[m]:
            rpeaks = peaks[1:][take][valid]
            base[m] = [np.mean(rv)*1000,
                       np.sqrt(np.mean(np.diff(rv)**2))*1000,
                       np.std(signal[rpeaks]),
                       np.std(rv)*1000]

    candidates = np.flatnonzero(clean & (labels == "N")
                                & np.isfinite(base).all(axis=1))
    if len(candidates) < CALIBRATION_N:
        return None
    calibration = candidates[:CALIBRATION_N]
    cutoff = int(calibration[-1])
    center = np.median(base[calibration], axis=0)
    mad = np.median(np.abs(base[calibration]-center), axis=0)
    scale = 1.4826*mad
    # Sıfıra çok yakın kalibrasyon yayılımı kişisel z'yi güvenilmez yapar.
    if np.any(scale < 1e-9):
        return None
    personal = (base-center)/scale
    evaluation = np.array([m for m in range(max(1, cutoff+1), len(labels)-1)
                           if clean[m-1:m+2].all()
                           and np.isfinite(base[m]).all()
                           and np.isfinite(personal[m]).all()])
    return base[evaluation], personal[evaluation], labels[evaluation] == "A", cutoff


learn_rows, test_rows, skipped = [], [], []
for no, rec in enumerate(learn+test, 1):
    table = record_table(rec)
    if table is None:
        skipped.append(rec)
        print(f"[{no:02d}/{len(learn)+len(test)}] {rec}: kalibrasyon yetersiz", flush=True)
        continue
    base, personal, label, cutoff = table
    row = (rec, base, personal, label, cutoff)
    (learn_rows if rec in groups else test_rows).append(row)
    print(f"[{no:02d}/{len(learn)+len(test)}] {rec}: referans sonu={cutoff}, test={len(label)}", flush=True)


def stack(rows):
    base = np.vstack([r[1] for r in rows])
    personal = np.vstack([r[2] for r in rows])
    y = np.concatenate([r[3] for r in rows])
    rec = np.concatenate([[r[0]]*len(r[3]) for r in rows])
    return base, personal, y, rec


base_learn, personal_learn, y_learn, rec_learn = stack(learn_rows)
base_test, personal_test, y_test, rec_test = stack(test_rows)
group_learn = np.array([groups[r] for r in rec_learn])
feature_sets = {
    "nufus_4": (base_learn, base_test),
    "kisisel_z_4": (personal_learn, personal_test),
    "hibrit_8": (np.c_[base_learn, personal_learn],
                 np.c_[base_test, personal_test]),
}


def make_model():
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced",
                                  random_state=0)),
    ])


gkf = GroupKFold(n_splits=5)
cv_results = {}
for name, (X, _) in feature_sets.items():
    pred = np.zeros(len(y_learn), bool)
    for tr, va in gkf.split(X, y_learn, group_learn):
        if set(group_learn[tr]) & set(group_learn[va]):
            raise AssertionError("Kişi sızıntısı")
        model = make_model(); model.fit(X[tr], y_learn[tr])
        pred[va] = model.predict(X[va])
    cv_results[name] = {"BA": float(balanced_accuracy_score(y_learn, pred)),
                        "F1": float(f1_score(y_learn, pred))}

# x testine bakmadan, yalnız öğrenme kayıtlarındaki kişi bazlı BA ile seçim.
selected = max(cv_results, key=lambda k: cv_results[k]["BA"])
test_results = {}
for name, (X, Xt) in feature_sets.items():
    model = make_model(); model.fit(X, y_learn)
    pred = model.predict(Xt)
    tn, fp, fn, tp = confusion_matrix(y_test, pred,
                                      labels=[False, True]).ravel()
    test_results[name] = {
        "BA": float(balanced_accuracy_score(y_test, pred)),
        "F1": float(f1_score(y_test, pred)),
        "sensitivity": float(tp/(tp+fn)),
        "specificity": float(tn/(tn+fp)),
        "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp),
    }

result = {
    "calibration": "Her kaydın ilk 10 temiz N dakikası; son kalibrasyon dakikasına kadar test dışı",
    "learn_records_used": len(learn_rows),
    "test_records_used": len(test_rows),
    "skipped_records": skipped,
    "minutes": {"learn": int(len(y_learn)), "test": int(len(y_test))},
    "group_cv_on_learn": cv_results,
    "selected_without_x": selected,
    "x_test_exploratory": test_results,
    "note": "N etiketleri bağımsız normal-uyku kalibrasyonu varmış gibi kullanıldı; gerçek hayatta bu referans ayrıca doğrulanmalıdır.",
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
print("Sonuç:", OUT)
