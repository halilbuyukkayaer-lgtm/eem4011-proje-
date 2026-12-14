"""Colab keşif deneyi: 35 öğrenme kaydı -> x01-x35 bağımsız test.

Üç dakikalık 0,5-35 Hz EKG'nin orta dakikasını A/N olarak sınıflandırır.
Test kayıtları eğitim, erken durdurma, eşik veya model seçimi için kullanılmaz.
"""
import sys, subprocess, importlib.util
needed = {'wfdb': 'wfdb', 'scipy': 'scipy', 'sklearn': 'scikit-learn'}
missing = [package for module, package in needed.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])

from pathlib import Path
import copy, json, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
import wfdb

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Aygıt:', DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')

ROOT = Path('/content/apnea_derin_deney')
DATA = ROOT / 'data'; OUT = ROOT / 'sonuclar'
DATA.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
learn = [f'a{i:02d}' for i in range(1,21)] + [f'b{i:02d}' for i in range(1,6)] + [f'c{i:02d}' for i in range(1,11)]
test = [f'x{i:02d}' for i in range(1,36)]
records = learn + test
files = [r + ext for r in records for ext in ('.hea','.dat','.apn')]
missing_files = [f for f in files if not (DATA/f).exists()]
if missing_files:
    print('İndirilecek dosya:', len(missing_files))
    wfdb.dl_files('apnea-ecg', str(DATA), missing_files)

b_wide, a_wide = butter(2, [.5, 35], btype='bandpass', fs=100)
b_peak, a_peak = butter(2, [5, 20], btype='bandpass', fs=100)

def constant_run_seconds(x):
    same = np.diff(x) == 0
    if not same.any(): return 0.0
    edge = np.diff(np.r_[False, same, False].astype(np.int8))
    return float(np.max(np.flatnonzero(edge == -1) - np.flatnonzero(edge == 1)) / 100)

signals, labels, clean = {}, {}, {}
for no, rec in enumerate(records, 1):
    raw = wfdb.rdrecord(str(DATA/rec)).p_signal[:,0].astype(np.float64)
    lab = np.asarray(wfdb.rdann(str(DATA/rec), 'apn').symbol)
    wide = filtfilt(b_wide, a_wide, raw)
    peak_signal = filtfilt(b_peak, a_peak, raw)
    centered = peak_signal - np.median(peak_signal)
    if abs(np.percentile(centered,.5)) > np.percentile(centered,99.5): centered = -centered
    pk = find_peaks(centered, distance=30, height=.5*np.percentile(centered,99))[0]
    rr = np.diff(pk)/100; rr_min = pk[1:]//6000
    p2p = np.array([np.ptp(raw[m*6000:min((m+1)*6000,len(raw))]) for m in range(len(lab))])
    record_median = np.median(p2p[p2p>0])
    good = np.zeros(len(lab), dtype=bool)
    for m in range(len(lab)):
        start, end = m*6000, (m+1)*6000
        if end > len(raw): continue
        minute = raw[start:end]
        count = int(np.sum((pk >= start) & (pk < end)))
        r = rr[rr_min == m]; valid = (r >= .3) & (r <= 2.0)
        rejected = 1-valid.mean() if len(r) else 1.0
        good[m] = (constant_run_seconds(minute) < 1 and
                   p2p[m]/record_median >= .1 and 40 <= count <= 200 and
                   valid.sum() >= 30 and rejected <= .2)
    # Her kayıt kendi etiketsiz genlik ölçeğiyle normalize edilir.
    scale = np.percentile(np.abs(wide), 95)
    signals[rec] = np.clip(wide/scale, -8, 8).astype(np.float32)
    labels[rec], clean[rec] = lab, good
    print(f'[{no:02d}/{len(records)}] {rec}: temiz {good.sum()}/{len(good)}', flush=True)

# Sabit doğrulama kayıtları; c05-c06 birlikte öğrenmede kalır.
validation_records = {'a04','a08','a12','a16','a20','b05','c04','c09'}
fit_records = [r for r in learn if r not in validation_records]
val_records = [r for r in learn if r in validation_records]

def make_index(selected):
    result=[]
    for rec in selected:
        # Üç dakikanın tamamı temiz ve tam; hedef orta dakika.
        for m in range(1, len(labels[rec])-1):
            if clean[rec][m-1:m+2].all(): result.append((rec,m))
    return result

fit_index, val_index, test_index = map(make_index, (fit_records,val_records,test))
print('Pencere sayıları:', {'eğitim':len(fit_index), 'doğrulama':len(val_index), 'test':len(test_index)})

class Windows(Dataset):
    def __init__(self, index): self.index=index
    def __len__(self): return len(self.index)
    def __getitem__(self, i):
        rec,m=self.index[i]; start=(m-1)*6000
        x=signals[rec][start:start+18000]
        return torch.from_numpy(x[None,:]), torch.tensor(float(labels[rec][m]=='A'))

class Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.main=nn.Sequential(nn.Conv1d(cin,cout,7,stride,3,bias=False),nn.BatchNorm1d(cout),nn.GELU(),
                                nn.Conv1d(cout,cout,5,1,2,bias=False),nn.BatchNorm1d(cout))
        self.skip=nn.Sequential(nn.Conv1d(cin,cout,1,stride,bias=False),nn.BatchNorm1d(cout))
        self.act=nn.GELU()
    def forward(self,x): return self.act(self.main(x)+self.skip(x))

class DeepCNNBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.stems=nn.ModuleList([nn.Conv1d(1,16,k,4,k//2,bias=False) for k in (7,15,31)])
        self.norm=nn.Sequential(nn.BatchNorm1d(48),nn.GELU())
        self.body=nn.Sequential(Residual(48,64,4),Residual(64,96,4),Residual(96,128,4))
        self.rnn=nn.LSTM(128,64,num_layers=1,batch_first=True,bidirectional=True)
        self.attn=nn.Sequential(nn.Linear(128,32),nn.Tanh(),nn.Linear(32,1))
        self.head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.35),nn.Linear(64,1))
    def forward(self,x):
        z=self.norm(torch.cat([layer(x) for layer in self.stems],dim=1))
        z=self.body(z).transpose(1,2)
        z,_=self.rnn(z)
        weight=torch.softmax(self.attn(z).squeeze(-1),dim=1)
        return self.head(torch.sum(z*weight.unsqueeze(-1),dim=1)).squeeze(1)

def loader(index, shuffle, batch=64):
    return DataLoader(Windows(index),batch_size=batch,shuffle=shuffle,num_workers=2,
                      pin_memory=torch.cuda.is_available(),persistent_workers=True)
fit_loader, val_loader, test_loader = loader(fit_index,True), loader(val_index,False), loader(test_index,False)
yfit=np.array([labels[r][m]=='A' for r,m in fit_index]); pos=yfit.sum(); neg=len(yfit)-pos
model=DeepCNNBiLSTM().to(DEVICE)
loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg/pos,device=DEVICE))
optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=2e-3,epochs=100,steps_per_epoch=len(fit_loader))

def evaluate(data_loader):
    model.eval(); probability=[]; actual=[]; loss_sum=0
    with torch.no_grad():
        for x,y in data_loader:
            x,y=x.to(DEVICE,non_blocking=True),y.to(DEVICE,non_blocking=True)
            logits=model(x); loss_sum += float(loss_fn(logits,y))*len(y)
            probability.extend(torch.sigmoid(logits).cpu().numpy()); actual.extend(y.cpu().numpy())
    actual=np.asarray(actual,dtype=bool); probability=np.asarray(probability); pred=probability>=.5
    return loss_sum/len(actual),balanced_accuracy_score(actual,pred),f1_score(actual,pred),actual,probability

best_state=None; best_val_ba=-np.inf; best_epoch=0; patience=100
history=[]
for epoch in range(1,101):
    model.train(); total=0
    for x,y in fit_loader:
        x,y=x.to(DEVICE,non_blocking=True),y.to(DEVICE,non_blocking=True)
        optimizer.zero_grad(set_to_none=True); loss=loss_fn(model(x),y); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.0); optimizer.step(); scheduler.step()
        total += float(loss.detach())*len(y)
    val_loss,val_ba,val_f1,_,_=evaluate(val_loader)
    history.append({'epoch':epoch,'train_loss':total/len(fit_index),'val_loss':val_loss,'val_BA':val_ba,'val_F1':val_f1})
    print(f'Dönem {epoch:02d}: kayıp={total/len(fit_index):.4f}, val BA={val_ba:.4f}, F1={val_f1:.4f}',flush=True)
    # Ana başarı ölçütümüz BA olduğu için model seçimi yalnız doğrulama BA'sıyla yapılır.
    # Bağımsız x01-x35 test sonuçları bu seçimde kullanılmaz.
    if val_ba > best_val_ba+1e-4:
        best_val_ba,best_epoch,best_state=val_ba,epoch,copy.deepcopy(model.state_dict())
    elif epoch-best_epoch >= patience:
        print('Erken durdurma'); break

model.load_state_dict(best_state)
test_loss,test_ba,test_f1,ytest,ptest=evaluate(test_loader)
pred=ptest>=.5; tn,fp,fn,tp=confusion_matrix(ytest,pred,labels=[False,True]).ravel()
result={'model':'Deep multi-scale CNN + BiLSTM attention','train_records':fit_records,
        'validation_records':val_records,'test_records':test,'best_epoch':best_epoch,
        'windows':{'train':len(fit_index),'validation':len(val_index),'test':len(test_index)},
        'test_BA':float(test_ba),'test_F1':float(test_f1),
        'test_sensitivity':float(tp/(tp+fn)),'test_specificity':float(tn/(tn+fp)),
        'TP':int(tp),'FN':int(fn),'TN':int(tn),'FP':int(fp),'history':history,
        'note':'Keşif deneyi; x01-x35 yalnız son bağımsız testte kullanıldı.'}
(OUT/'20_derin_cnn_bilstm_sonuc.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
torch.save({'state_dict':model.state_dict(),'result':result},OUT/'20_derin_cnn_bilstm.pt')
print(json.dumps({k:v for k,v in result.items() if k not in ('history','train_records','validation_records','test_records')},ensure_ascii=False,indent=2))
print('Sonuç:',OUT/'20_derin_cnn_bilstm_sonuc.json')
