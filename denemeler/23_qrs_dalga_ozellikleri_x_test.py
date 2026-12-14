"""Keşif: dört ritim özelliğine açıklanabilir QRS dalga özellikleri ekle.

R tepeleri 5-20 Hz'de bulunur; QRS biçimi 0,5-35 Hz'de ölçülür.
Özellik bloğu yalnız 34 öğrenme kaydindeki kişi bazlı 5 kat BA ile seçilir.
x01-x35 yalnız seçilen sabit sistemin son keşif testidir.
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
OUT = ROOT / "denemeler/23_qrs_dalga_ozellikleri_x_test_sonuc.json"
groups = {r["record"]: int(r["person_group"]) for r in csv.DictReader(
    (ROOT / "veri/03_kayit_kisi_gruplari.csv").open())}
learn = list(groups)  # c05 yok: 34 kayıt, 24 kişi
test = [f"x{i:02d}" for i in range(1, 36)]
b_peak, a_peak = butter(2, [5, 20], btype="bandpass", fs=100)
b_shape, a_shape = butter(2, [.5, 35], btype="bandpass", fs=100)

base_names = ["mean_rr_ms", "rmssd_ms", "r_amp_std", "sdnn_ms"]
central_names = ["qrs_area_med", "up_slope_med", "down_slope_med",
                 "r_amp_med", "template_corr_med", "energy_duration90_med_ms"]
variation_names = ["r_amp_iqr_ratio", "r_amp_rmssd_ratio",
                   "qrs_area_iqr_ratio", "up_slope_iqr_ratio",
                   "down_slope_iqr_ratio", "template_corr_iqr",
                   "energy_duration90_iqr_ms"]
all_names = base_names + central_names + variation_names


def constant_run_seconds(x):
    same = np.diff(x) == 0
    if not same.any(): return 0.0
    edge = np.diff(np.r_[False, same, False].astype(np.int8))
    return float(np.max(np.flatnonzero(edge == -1)
                        - np.flatnonzero(edge == 1))/100)


def iqr(x):
    return float(np.percentile(x, 75)-np.percentile(x, 25))


def safe_ratio(a, b):
    return float(a/max(abs(b), 1e-9))


def shape_summary(beats):
    shape = np.stack(beats)
    shape = shape-np.median(shape[:, :3], axis=1, keepdims=True)
    amp = shape[:, 10]
    area = np.trapezoid(np.abs(shape[:, 3:20]), dx=.01, axis=1)
    up = np.max(np.diff(shape[:, 5:11], axis=1), axis=1)*100
    down = -np.min(np.diff(shape[:, 10:16], axis=1), axis=1)*100

    template = np.median(shape, axis=0)
    template0 = template-template.mean()
    centered = shape-shape.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(centered, axis=1)*np.linalg.norm(template0)
    corr = np.divide(centered@template0, denom,
                     out=np.zeros(len(shape)), where=denom > 0)

    # R çevresindeki mutlak enerjinin %5-%95 aralığı: klinik QRS süresi değil,
    # örnekleme içinde karşılaştırılabilir bir enerji-yayılım ölçüsüdür.
    energy = shape[:, 3:20]**2
    cumulative = np.cumsum(energy, axis=1)
    total = cumulative[:, -1]
    lo = np.array([np.searchsorted(c, .05*t) for c, t in zip(cumulative, total)])
    hi = np.array([np.searchsorted(c, .95*t) for c, t in zip(cumulative, total)])
    duration = (hi-lo+1)*10.0

    central = [np.median(area), np.median(up), np.median(down),
               np.median(amp), np.median(corr), np.median(duration)]
    variation = [safe_ratio(iqr(amp), np.median(amp)),
                 safe_ratio(np.sqrt(np.mean(np.diff(amp)**2)), np.median(amp)),
                 safe_ratio(iqr(area), np.median(area)),
                 safe_ratio(iqr(up), np.median(up)),
                 safe_ratio(iqr(down), np.median(down)),
                 iqr(corr), iqr(duration)]
    return np.asarray(central+variation, float)


def process(rec):
    raw = wfdb.rdrecord(str(DATA/rec)).p_signal[:, 0].astype(float)
    label = np.asarray(wfdb.rdann(str(DATA/rec), "apn").symbol)
    peak_signal = filtfilt(b_peak, a_peak, raw)
    shape_signal = filtfilt(b_shape, a_shape, raw)
    centered = peak_signal-np.median(peak_signal)
    invert = abs(np.percentile(centered, .5)) > np.percentile(centered, 99.5)
    if invert:
        centered = -centered; shape_signal = -shape_signal
    peaks = find_peaks(centered, distance=30,
                       height=.5*np.percentile(centered, 99))[0]
    rr = np.diff(peaks)/100; rr_minute = peaks[1:]//6000
    p2p = np.array([np.ptp(raw[m*6000:min((m+1)*6000, len(raw))])
                    for m in range(len(label))])
    record_median = np.median(p2p[p2p > 0])
    clean = np.zeros(len(label), bool)
    features = np.full((len(label), len(all_names)), np.nan)

    for m in range(len(label)):
        start, end = m*6000, (m+1)*6000
        if end > len(raw): continue
        take = rr_minute == m
        r = rr[take]; valid = (r >= .3) & (r <= 2.0); rv = r[valid]
        count = int(np.sum((peaks >= start) & (peaks < end)))
        rejected = 1-valid.mean() if len(r) else 1.0
        clean[m] = (constant_run_seconds(raw[start:end]) < 1
                    and p2p[m]/record_median >= .1
                    and 40 <= count <= 200 and valid.sum() >= 30
                    and rejected <= .2)
        if not clean[m]: continue
        rpeaks = peaks[1:][take][valid]
        beats = []
        for pos in rpeaks:
            if pos < 13 or pos+16 >= len(raw): continue
            refined = pos-3+int(np.argmax(shape_signal[pos-3:pos+4]))
            beat = shape_signal[refined-10:refined+13]
            if len(beat) == 23 and np.isfinite(beat).all(): beats.append(beat)
        if len(beats) < 30: continue
        base = [np.mean(rv)*1000,
                np.sqrt(np.mean(np.diff(rv)**2))*1000,
                np.std(peak_signal[rpeaks]), np.std(rv)*1000]
        features[m] = np.r_[base, shape_summary(beats)]

    index = np.array([m for m in range(1, len(label)-1)
                      if clean[m-1:m+2].all()
                      and np.isfinite(features[m]).all()])
    return features[index], label[index] == "A"


learn_rows=[]; test_rows=[]
for no, rec in enumerate(learn+test, 1):
    X, y = process(rec)
    row=(rec, X, y)
    (learn_rows if rec in groups else test_rows).append(row)
    print(f"[{no:02d}/{len(learn)+len(test)}] {rec}: {len(y)} dakika", flush=True)


def stack(rows):
    return (np.vstack([r[1] for r in rows]),
            np.concatenate([r[2] for r in rows]),
            np.concatenate([[r[0]]*len(r[2]) for r in rows]))


X, y, record = stack(learn_rows); Xt, yt, test_record = stack(test_rows)
group = np.array([groups[r] for r in record])
blocks = {
    "ritim_4": list(range(4)),
    "ritim_4+qrs_orta_6": list(range(10)),
    "ritim_4+qrs_degiskenlik_7": list(range(4))+list(range(10,17)),
    "ritim_4+tum_qrs_13": list(range(17)),
}


def model():
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000,
                                               class_weight="balanced",
                                               random_state=0))])


gkf=GroupKFold(n_splits=5); cv={}
for name, columns in blocks.items():
    pred=np.zeros(len(y), bool)
    for tr, va in gkf.split(X[:, columns], y, group):
        if set(group[tr]) & set(group[va]): raise AssertionError("Kişi sızıntısı")
        clf=model(); clf.fit(X[tr][:, columns], y[tr]); pred[va]=clf.predict(X[va][:, columns])
    cv[name]={"BA":float(balanced_accuracy_score(y,pred)),
              "F1":float(f1_score(y,pred))}

selected=max(cv, key=lambda k:cv[k]["BA"])
columns=blocks[selected]; clf=model(); clf.fit(X[:, columns],y)
pred=clf.predict(Xt[:, columns]); tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[False,True]).ravel()
test_result={"BA":float(balanced_accuracy_score(yt,pred)),
             "F1":float(f1_score(yt,pred)),
             "sensitivity":float(tp/(tp+fn)), "specificity":float(tn/(tn+fp)),
             "TP":int(tp),"FN":int(fn),"TN":int(tn),"FP":int(fp)}
result={"learn_records":len(learn),"test_records":len(test),
        "minutes":{"learn":len(y),"test":len(yt)},"feature_names":all_names,
        "group_cv_on_learn":cv,"selected_without_x":selected,
        "selected_features":[all_names[i] for i in columns],
        "x_test_exploratory":test_result,
        "note":"Özellik bloğu yalnız öğrenme kayıtlarındaki kişi bazlı BA ile seçildi; x test seçime katılmadı."}
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(result,ensure_ascii=False,indent=2));print("Sonuç:",OUT)
