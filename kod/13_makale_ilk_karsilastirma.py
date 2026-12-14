"""Aynı dakikalarda ritim baseline'ı ile ritim + QRS alanı EDR karşılaştırması.

12 numaralı kodun veri hazırlığını ve son model tahminlerini aynen kullanır.
Yalnız dört ritim özelliğiyle ikinci bir lojistik regresyon eğitir.
"""

from pathlib import Path
import runpy

import numpy as np
from sklearn.metrics import balanced_accuracy_score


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
