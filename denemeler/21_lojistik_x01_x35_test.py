"""Keşif: dört açıklanabilir özellikli lojistik regresyonu x01-x35'te ölç.

Eğitim: a01-a20, b01-b05, c01-c10.
Test: x01-x35. Test, ölçekleme veya model ayarı için kullanılmaz.
Derin deneyle aynı kalite kuralları ve üç temiz dakika koşulu kullanılır.
"""
from pathlib import Path
import json
import os

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get(
    "APNEA_DATA_DIR",
    "/home/baris/.codex/.chatgpt-projects/g-p-6abd168410148191a54b53270fa904ff/Apnea Detection/data/source_full",
))
OUT = ROOT / "denemeler/21_lojistik_x01_x35_sonuc.json"

learn = ([f"a{i:02d}" for i in range(1, 21)]
         + [f"b{i:02d}" for i in range(1, 6)]
         + [f"c{i:02d}" for i in range(1, 11) if i != 5])
test = [f"x{i:02d}" for i in range(1, 36)]
b_peak, a_peak = butter(2, [5, 20], btype="bandpass", fs=100)


def constant_run_seconds(x):
    same = np.diff(x) == 0
    if not same.any():
        return 0.0
    edge = np.diff(np.r_[False, same, False].astype(np.int8))
    return float(np.max(np.flatnonzero(edge == -1)
                        - np.flatnonzero(edge == 1)) / 100)


def process_record(rec):
    raw = wfdb.rdrecord(str(DATA / rec)).p_signal[:, 0].astype(np.float64)
    labels = np.asarray(wfdb.rdann(str(DATA / rec), "apn").symbol)
    signal = filtfilt(b_peak, a_peak, raw)
    centered = signal - np.median(signal)
    if abs(np.percentile(centered, .5)) > np.percentile(centered, 99.5):
        centered = -centered
    peaks = find_peaks(centered, distance=30,
                       height=.5 * np.percentile(centered, 99))[0]
    rr = np.diff(peaks) / 100
    rr_minute = peaks[1:] // 6000
    p2p = np.array([np.ptp(raw[m*6000:min((m+1)*6000, len(raw))])
                    for m in range(len(labels))])
    record_median = np.median(p2p[p2p > 0])
    clean = np.zeros(len(labels), dtype=bool)
    features = np.full((len(labels), 4), np.nan)

    for m in range(len(labels)):
        start, end = m * 6000, (m + 1) * 6000
        if end > len(raw):
            continue
        minute = raw[start:end]
        count = int(np.sum((peaks >= start) & (peaks < end)))
        take = rr_minute == m
        r = rr[take]
        valid = (r >= .3) & (r <= 2.0)
        rv = r[valid]
        rejected = 1 - valid.mean() if len(r) else 1.0
        clean[m] = (constant_run_seconds(minute) < 1
                    and p2p[m] / record_median >= .1
                    and 40 <= count <= 200
                    and valid.sum() >= 30
                    and rejected <= .2)
        if clean[m]:
            rpeaks = peaks[1:][take][valid]
            features[m] = [
                np.mean(rv) * 1000,
                np.sqrt(np.mean(np.diff(rv) ** 2)) * 1000,
                np.std(signal[rpeaks]),
                np.std(rv) * 1000,
            ]
    return labels, clean, features


X_train, y_train, X_test, y_test = [], [], [], []
counts = {"train": 0, "test": 0}
for number, rec in enumerate(learn + test, 1):
    labels, clean, features = process_record(rec)
    # Derin deneydeki gibi hedef dakikanın öncesi, kendisi ve sonrası temiz olmalı.
    index = np.array([m for m in range(1, len(labels)-1)
                      if clean[m-1:m+2].all()
                      and np.isfinite(features[m]).all()])
    if rec in learn:
        X_train.extend(features[index]); y_train.extend(labels[index] == "A")
        counts["train"] += len(index)
    else:
        X_test.extend(features[index]); y_test.extend(labels[index] == "A")
        counts["test"] += len(index)
    print(f"[{number:02d}/{len(learn)+len(test)}] {rec}: kullanılabilir {len(index)}", flush=True)

X_train = np.asarray(X_train); y_train = np.asarray(y_train, dtype=bool)
X_test = np.asarray(X_test); y_test = np.asarray(y_test, dtype=bool)
model = Pipeline([
    ("scale", StandardScaler()),
    ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)),
])
model.fit(X_train, y_train)
prediction = model.predict(X_test)
tn, fp, fn, tp = confusion_matrix(y_test, prediction,
                                   labels=[False, True]).ravel()
result = {
    "model": "StandardScaler + balanced LogisticRegression",
    "features": ["mean_rr_ms", "rmssd_ms", "r_amplitude_std", "sdnn_ms"],
    "train_records": len(learn),
    "test_records": len(test),
    "windows": counts,
    "test_BA": float(balanced_accuracy_score(y_test, prediction)),
    "test_F1": float(f1_score(y_test, prediction)),
    "test_sensitivity": float(tp / (tp + fn)),
    "test_specificity": float(tn / (tn + fp)),
    "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp),
    "note": "Keşif deneyi; x01-x35 yalnız son sabit testte kullanıldı.",
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
print("Sonuç:", OUT)
