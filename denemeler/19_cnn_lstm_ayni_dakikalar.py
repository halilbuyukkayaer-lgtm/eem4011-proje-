"""Keşif deneyi: aynı temiz merkez dakikalarda küçük CNN-LSTM.

Girdi: beş ardışık dakikanın 0,5–35 Hz EKG'si; hedef: orta dakikanın A/N etiketi.
Komşu dakika kalite dışıysa sıfırlarla maskelenir. Kişi katları değişmez.
Bu deney önceki testler görüldükten sonra tasarlandığı için doğrulayıcı değildir.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import random
import numpy as np
import torch
from scipy.signal import butter, filtfilt
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
import wfdb

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('APNEA_DATA_DIR', 'data'))
CACHE = ROOT / 'veri/cache_cnn_lstm_0p5_35'
CACHE.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=8)
parser.add_argument('--smoke', action='store_true')
args = parser.parse_args()

torch.set_num_threads(min(8, os.cpu_count() or 1))
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

rows = list(csv.DictReader((ROOT / 'denemeler/17_dakika_kalite_karari.csv').open()))
clean = [r for r in rows if r['quality_status'] == 'temiz']
assert len(clean) == 16313
fold_map = {int(r['person_group']): int(r['fold']) for r in csv.DictReader(
    (ROOT / 'veri/06_kisi_katlari.csv').open())}
good = {(r['record'], int(r['minute'])) for r in clean}
records = sorted({r['record'] for r in rows})
b, a = butter(2, [.5, 35], btype='bandpass', fs=100)

# Bu önbellek veri türevidir; GitHub'a yüklenmez. Ölçek etiketsiz kayıttan gelir.
for j, rec in enumerate(records, 1):
    dest = CACHE / f'{rec}.npy'
    if not dest.exists():
        x = wfdb.rdrecord(str(SOURCE / rec)).p_signal[:, 0]
        s = filtfilt(b, a, x)
        scale = float(np.percentile(np.abs(s), 95))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'{rec}: sıfır/bozuk ölçek')
        s = np.clip(s / scale, -8, 8).astype(np.float32)
        np.save(dest, s)
    print(f'Önbellek [{j:02d}/{len(records)}] {rec}', flush=True)
signals = {rec: np.load(CACHE / f'{rec}.npy', mmap_mode='r') for rec in records}

class MinuteWindows(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        row = clean[int(self.indices[pos])]
        rec, minute = row['record'], int(row['minute'])
        out = np.zeros((5, 6000), dtype=np.float32)
        signal = signals[rec]
        for j, offset in enumerate(range(-2, 3)):
            neighbor = minute + offset
            start = neighbor * 6000
            if (rec, neighbor) in good and start >= 0 and start + 6000 <= len(signal):
                out[j] = signal[start:start+6000]
        return torch.from_numpy(out), torch.tensor(float(row['label'] == 'A'), dtype=torch.float32)

class SmallCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=9, stride=4, padding=4), nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(8, 16, kernel_size=7, stride=4, padding=3), nn.ReLU())
        self.lstm = nn.LSTM(input_size=32, hidden_size=16,
                            batch_first=True, bidirectional=True)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        batch = x.shape[0]
        z = self.cnn(x.reshape(batch * 5, 1, 6000))
        z = torch.cat((z.mean(dim=-1), z.std(dim=-1)), dim=1)
        z = z.reshape(batch, 5, 32)
        h, _ = self.lstm(z)
        return self.output(h[:, 2, :]).squeeze(1)

y = np.array([r['label'] == 'A' for r in clean], dtype=bool)
group = np.array([int(r['person_group']) for r in clean])
folds = np.array([fold_map[g] for g in group])
pred = np.zeros(len(clean), dtype=bool)
prob = np.full(len(clean), np.nan)
fold_result = []

for fold in range(1, 6):
    train_idx = np.flatnonzero(folds != fold)
    test_idx = np.flatnonzero(folds == fold)
    assert not (set(group[train_idx]) & set(group[test_idx]))
    train_loader = DataLoader(MinuteWindows(train_idx), batch_size=16,
                              shuffle=True, num_workers=0)
    test_loader = DataLoader(MinuteWindows(test_idx), batch_size=32,
                             shuffle=False, num_workers=0)
    torch.manual_seed(fold)
    model = SmallCNNLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    positive = int(y[train_idx].sum())
    negative = len(train_idx) - positive
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negative / positive))
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for batch_no, (x, target) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(target)
            seen += len(target)
            if args.smoke and batch_no >= 2:
                break
        print(f'Kat {fold}, dönem {epoch}/{args.epochs}, eğitim kaybı={total_loss/seen:.4f}',
              flush=True)
        if args.smoke:
            break
    if args.smoke:
        print('Kısa çalışma denetimi tamamlandı; başarı sonucu hesaplanmadı.')
        break
    model.eval()
    result = []
    with torch.no_grad():
        for x, _ in test_loader:
            result.extend(torch.sigmoid(model(x)).numpy().tolist())
    prob[test_idx] = result
    pred[test_idx] = prob[test_idx] >= .5
    fold_result.append({'fold': fold, 'test_minutes': len(test_idx),
                        'test_people': int(len(set(group[test_idx]))),
                        'BA': float(balanced_accuracy_score(y[test_idx], pred[test_idx])),
                        'F1': float(f1_score(y[test_idx], pred[test_idx], zero_division=0))})
    print(f"Kat {fold}: BA={fold_result[-1]['BA']:.4f}; F1={fold_result[-1]['F1']:.4f}", flush=True)

if not args.smoke:
    assert np.isfinite(prob).all()
    out = {'name': 'CNN-LSTM 0,5–35 Hz, 5 dakika bağlam',
           'center_minutes': len(clean), 'person_groups': len(set(group)),
           'epochs_fixed': args.epochs, 'seed': 0,
           'BA': float(balanced_accuracy_score(y, pred)),
           'F1': float(f1_score(y, pred, zero_division=0)),
           'folds': fold_result,
           'note': 'Önceki test sonuçları görüldükten sonra tasarlanmış keşif deneyi.'}
    dest = ROOT / 'denemeler/19_cnn_lstm_sonuc.json'
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    pred_path = ROOT / 'veri/19_cnn_lstm_tahminler.csv'
    with pred_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['record', 'person_group', 'minute', 'label', 'fold', 'prob_A', 'pred_A'])
        for row, fold, p, decision in zip(clean, folds, prob, pred):
            writer.writerow([row['record'], row['person_group'], row['minute'],
                             row['label'], fold, p, int(decision)])
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(pred_path)
