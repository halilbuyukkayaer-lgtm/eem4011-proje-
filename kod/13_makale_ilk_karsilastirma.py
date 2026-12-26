"""Aynı dakikalarda ritim baseline'ı ile ritim + QRS alanı EDR karşılaştırması.

12 numaralı kodun veri hazırlığını ve son model tahminlerini aynen kullanır.
Yalnız dört ritim özelliğiyle ikinci bir lojistik regresyon eğitir.
"""

from pathlib import Path
import runpy
import csv
import json

import numpy as np
import wfdb
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


root = Path(__file__).resolve().parents[1]
state = runpy.run_path(str(root / "kod/12_son_model_guven_araligi.py"))

X = state["X"]
y = state["y"]
group = state["group"]
record = state["record"]
folds = state["fold"]
final_prediction = state["pred"]
baseline_prediction = np.zeros(len(y), dtype=bool)

for fold_number in np.unique(folds):
    train = np.flatnonzero(folds != fold_number)
    test = np.flatnonzero(folds == fold_number)
    assert not (set(group[train]) & set(group[test]))
    baseline = state["model"]()
    baseline.fit(X[train, :4], y[train])
    baseline_prediction[test] = baseline.predict(X[test, :4])
    print(
        f"Kat {fold_number}: test={len(test)} dakika, "
        f"{len(np.unique(record[test]))} kayıt, "
        f"{len(np.unique(group[test]))} kişi grubu"
    )

assert len(y) == len(final_prediction) == len(baseline_prediction)
print(f"Ortak test: {len(y)} dakika, {len(np.unique(record))} kayıt, "
      f"{len(np.unique(group))} kişi grubu")
print(f"Ritim baseline BA = {balanced_accuracy_score(y, baseline_prediction):.6f}")
print(f"Ritim + QRS alanı EDR BA = {balanced_accuracy_score(y, final_prediction):.6f}")

def scores(prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[False, True]).ravel()
    return {"BA": float(balanced_accuracy_score(y, prediction)),
            "F1": float(f1_score(y, prediction)),
            "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp)}

baseline_scores = scores(baseline_prediction)
proposed_scores = scores(final_prediction)
all_labels = [symbol for rec in np.unique(record)
              for symbol in wfdb.rdann(str(state["DATA"] / rec), "apn").symbol]
all_apnea = all_labels.count("A")
all_normal = all_labels.count("N")
assert all_apnea + all_normal == len(all_labels)
rng = np.random.default_rng(0)
people = np.unique(group)
indices = {person: np.flatnonzero(group == person) for person in people}
baseline_samples, proposed_samples, difference_samples = [], [], []
for _ in range(1000):
    sampled = rng.choice(people, len(people), replace=True)
    ii = np.concatenate([indices[person] for person in sampled])
    old = balanced_accuracy_score(y[ii], baseline_prediction[ii])
    new = balanced_accuracy_score(y[ii], final_prediction[ii])
    baseline_samples.append(old)
    proposed_samples.append(new)
    difference_samples.append(new - old)

result = {
    "records": int(len(np.unique(record))),
    "person_groups": int(len(people)),
    "windows": int(len(y)),
    "annotated_minutes": len(all_labels),
    "excluded_minutes": len(all_labels) - len(y),
    "annotated_apnea": all_apnea,
    "annotated_normal": all_normal,
    "eligible_apnea": int(y.sum()),
    "eligible_normal": int((~y).sum()),
    "excluded_apnea": all_apnea - int(y.sum()),
    "excluded_normal": all_normal - int((~y).sum()),
    "comparison": "Aynı satırlarda ve aynı kişi bazlı beş katta kat dışı tahminler",
    "selection_note": "QRS alanı özellik kümesi aynı öğrenme kayıtlarındaki önceki keşif karşılaştırmalarından seçildi; güven aralığı seçim belirsizliğini kapsamaz.",
    "baseline": baseline_scores,
    "proposed": proposed_scores,
    "baseline_BA_95_CI": np.percentile(baseline_samples, [2.5, 97.5]).tolist(),
    "proposed_BA_95_CI": np.percentile(proposed_samples, [2.5, 97.5]).tolist(),
    "paired_BA_difference": proposed_scores["BA"] - baseline_scores["BA"],
    "paired_BA_difference_95_CI": np.percentile(difference_samples, [2.5, 97.5]).tolist(),
    "bootstrap": "Kişi grubu bazında eşleştirilmiş 1000 tekrar, tohum 0, yüzdelik yöntem",
}
out = root / "veri/13_makale_ortak_karsilastirma.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
with (root / "sonuclar.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["yontem", "metrik", "deger", "test_kaydi", "kisi_grubu", "gecerli_dakika", "dogrulama"])
    for name, prediction in (("Ritim 4 lojistik regresyon", baseline_prediction),
                             ("Ritim 4 ve QRS alani EDR 7 lojistik regresyon", final_prediction)):
        writer.writerow([name, "Dengeli dogruluk", f"{balanced_accuracy_score(y, prediction):.6f}",
                         result["records"], result["person_groups"], result["windows"],
                         "Kisi grubu bazli 5 katli capraz dogrulama"])
print(json.dumps(result, ensure_ascii=False, indent=2))
print("Sonuç:", out)
