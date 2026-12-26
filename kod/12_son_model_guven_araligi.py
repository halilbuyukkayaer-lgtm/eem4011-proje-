"""Son 11 özellikli model için kişi bazlı yüzde 95 güven aralığı.

Dört ritim ve yedi QRS alanı EDR özelliği, 34 öğrenme kaydında
24 kişi grubuna göre beş katlı sınanır. x kayıtları kullanılmaz.
"""
from pathlib import Path
import csv
import json
import os

import numpy as np
import wfdb
from scipy.signal import butter, detrend, filtfilt, find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get("APNEA_DATA_DIR",
    "/home/baris/.codex/.chatgpt-projects/g-p-6abd168410148191a54b53270fa904ff/Apnea Detection/data/source_full"))
OUT=ROOT/"veri/12_son_model_guven_araligi.json"
groups={r["record"]:int(r["person_group"]) for r in csv.DictReader(
    (ROOT/"veri/03_kayit_kisi_gruplari.csv").open())}
learn=list(groups);test=[]
FS=100; EDR_FS=4
b_peak,a_peak=butter(2,[5,20],btype="bandpass",fs=FS)
b_shape,a_shape=butter(2,[.5,35],btype="bandpass",fs=FS)
b_resp,a_resp=butter(2,[5/60,25/60],btype="bandpass",fs=EDR_FS)

base_names=["mean_rr_ms","rmssd_ms","r_amp_std","sdnn_ms"]
edr_names=["log_resp_power","log_low_resp_ratio","dominant_bpm",
           "spectral_concentration","spectral_entropy",
           "filtered_range","periodicity"]


def constant_run_seconds(x):
    same=np.diff(x)==0
    if not same.any():return 0.0
    edge=np.diff(np.r_[False,same,False].astype(np.int8))
    return float(np.max(np.flatnonzero(edge==-1)-np.flatnonzero(edge==1))/FS)


def robust_z(x):
    med=np.median(x);mad=np.median(np.abs(x-med))
    return (x-med)/max(1.4826*mad,1e-9)


def edr_features(times,values,start_s,end_s):
    take=(times>=start_s)&(times<end_s)
    t=times[take];v=values[take]
    if len(v)<100:return np.full(7,np.nan)
    z=robust_z(v);keep=np.abs(z)<=3.5;t=t[keep];z=z[keep]
    if len(z)<80:return np.full(7,np.nan)
    grid=np.arange(start_s,end_s,1/EDR_FS)
    series=np.interp(grid,t,z)
    series=detrend(series,type="linear")
    resp=filtfilt(b_resp,a_resp,series)
    tapered=series*np.hanning(len(series))
    freq=np.fft.rfftfreq(len(series),d=1/EDR_FS)
    power=np.abs(np.fft.rfft(tapered))**2
    low=(freq>=.01)&(freq<5/60)
    band=(freq>=5/60)&(freq<=25/60)
    low_power=float(power[low].sum());band_power=float(power[band].sum())
    bp=power[band];bf=freq[band]
    if band_power<=0 or not len(bp):return np.full(7,np.nan)
    dom=float(bf[np.argmax(bp)]);prob=bp/bp.sum()
    concentration=float(bp.max()/bp.sum())
    entropy=float(-np.sum(prob*np.log(prob+1e-15))/np.log(len(prob)))
    lag=max(1,int(round(EDR_FS/dom)))
    periodicity=float(np.corrcoef(resp[:-lag],resp[lag:])[0,1]) if lag<len(resp) else np.nan
    return np.array([np.log10(band_power+1e-12),
                     np.log10((low_power+1e-12)/(band_power+1e-12)),
                     dom*60,concentration,entropy,
                     np.percentile(resp,95)-np.percentile(resp,5),periodicity])


def process(rec):
    raw=wfdb.rdrecord(str(DATA/rec)).p_signal[:,0].astype(float)
    labels=np.asarray(wfdb.rdann(str(DATA/rec),"apn").symbol)
    peak_signal=filtfilt(b_peak,a_peak,raw);shape_signal=filtfilt(b_shape,a_shape,raw)
    centered=peak_signal-np.median(peak_signal)
    if abs(np.percentile(centered,.5))>np.percentile(centered,99.5):
        centered=-centered;shape_signal=-shape_signal
    peaks=find_peaks(centered,distance=30,height=.5*np.percentile(centered,99))[0]
    rr=np.diff(peaks)/FS;rr_minute=peaks[1:]//6000
    p2p=np.array([np.ptp(raw[m*6000:min((m+1)*6000,len(raw))]) for m in range(len(labels))])
    record_median=np.median(p2p[p2p>0]);clean=np.zeros(len(labels),bool)
    base=np.full((len(labels),4),np.nan)
    for m in range(len(labels)):
        start,end=m*6000,(m+1)*6000
        if end>len(raw):continue
        take=rr_minute==m;r=rr[take];valid=(r>=.3)&(r<=2.0);rv=r[valid]
        count=int(np.sum((peaks>=start)&(peaks<end)))
        rejected=1-valid.mean() if len(r) else 1.0
        clean[m]=(constant_run_seconds(raw[start:end])<1 and p2p[m]/record_median>=.1
                  and 40<=count<=200 and valid.sum()>=30 and rejected<=.2)
        if clean[m]:
            rpeaks=peaks[1:][take][valid]
            # İki RR değeri yalnız özgün dizide de ardışıksa RMSSD'ye girer.
            adjacent=valid[:-1]&valid[1:]
            if adjacent.sum()<29:
                clean[m]=False
                continue
            rmssd=np.sqrt(np.mean(np.diff(r)[adjacent]**2))*1000
            base[m]=[np.mean(rv)*1000,rmssd,
                     np.std(peak_signal[rpeaks]),np.std(rv)*1000]

    beat_t=[];amp=[];area=[]
    for pos in peaks:
        if pos<13 or pos+16>=len(raw):continue
        refined=pos-3+int(np.argmax(shape_signal[pos-3:pos+4]))
        beat=shape_signal[refined-10:refined+13]
        if len(beat)!=23 or not np.isfinite(beat).all():continue
        beat=beat-np.median(beat[:3]);qrs=beat[3:20]
        beat_t.append(refined/FS);amp.append(np.max(qrs)-np.min(qrs))
        area.append(np.trapezoid(np.abs(qrs),dx=1/FS))
    beat_t=np.asarray(beat_t);amp=np.asarray(amp);area=np.asarray(area)

    rows=[]
    for m in range(2,len(labels)-2):
        if not clean[m-2:m+3].all() or not np.isfinite(base[m]).all():continue
        start_s=(m-2)*60;end_s=(m+3)*60
        amp_f=edr_features(beat_t,amp,start_s,end_s)
        area_f=edr_features(beat_t,area,start_s,end_s)
        if np.isfinite(amp_f).all() and np.isfinite(area_f).all():
            rows.append((np.r_[base[m],amp_f,area_f],labels[m]=="A"))
    return rows


learn_rows=[];test_rows=[]
for no,rec in enumerate(learn+test,1):
    rows=process(rec);dest=learn_rows if rec in groups else test_rows
    dest.extend((rec,x,y) for x,y in rows)
    print(f"[{no:02d}/{len(learn)+len(test)}] {rec}: {len(rows)} pencere",flush=True)


def stack(rows):
    return (np.vstack([r[1] for r in rows]),
            np.asarray([r[2] for r in rows], bool),
            np.asarray([r[0] for r in rows]))

X, y, record = stack(learn_rows)
group = np.array([groups[r] for r in record])
cols = list(range(4)) + list(range(11, 18))

def model():
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000,
                                               class_weight="balanced",
                                               random_state=0))])

gkf = GroupKFold(n_splits=5)
pred = np.zeros(len(y), bool)
fold = np.zeros(len(y), int)
for fold_no, (tr, va) in enumerate(gkf.split(X[:, cols], y, group), 1):
    if set(group[tr]) & set(group[va]):
        raise AssertionError("Kişi sızıntısı")
    clf = model()
    clf.fit(X[tr][:, cols], y[tr])
    pred[va] = clf.predict(X[va][:, cols])
    fold[va] = fold_no

ba = float(balanced_accuracy_score(y, pred))
f1 = float(f1_score(y, pred, zero_division=0))

def person_bootstrap(y, pred, group, repeats=1000, seed=0):
    rng = np.random.default_rng(seed)
    people = np.unique(group)
    index = {p: np.flatnonzero(group == p) for p in people}
    ba_samples, f1_samples = [], []
    for _ in range(repeats):
        sampled = rng.choice(people, len(people), replace=True)
        ii = np.concatenate([index[p] for p in sampled])
        ba_samples.append(balanced_accuracy_score(y[ii], pred[ii]))
        f1_samples.append(f1_score(y[ii], pred[ii], zero_division=0))
    return ([float(v) for v in np.percentile(ba_samples, [2.5, 97.5])],
            [float(v) for v in np.percentile(f1_samples, [2.5, 97.5])])

ba_ci, f1_ci = person_bootstrap(y, pred, group, repeats=1000, seed=0)
tn, fp, fn, tp = confusion_matrix(y, pred, labels=[False, True]).ravel()
result = {
    "model": "ritim_4+alan_EDR_7",
    "records": len(learn),
    "person_groups": int(len(np.unique(group))),
    "windows": int(len(y)),
    "validation": "Kişi bazlı 5 katlı GroupKFold; kat dışı tahminler",
    "bootstrap": "24 kişi grubu, 1000 tekrar, tohum 0, yüzdelik yöntem",
    "rmssd_definition": "Yalnız özgün RR dizisinde ardışık ve ikisi de 0.3-2.0 s içinde olan en az 29 çift",
    "BA": ba,
    "BA_95_CI": ba_ci,
    "F1": f1,
    "F1_95_CI": f1_ci,
    "sensitivity": float(tp / (tp + fn)),
    "specificity": float(tn / (tn + fp)),
    "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp),
    "x_records_used": False
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
print("Sonuç:", OUT)
