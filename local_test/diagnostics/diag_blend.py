"""Does the diffusion output carry information IDW does not?

Decides whether Fix A (residual learning over IDW) is worth a retrain.
Two independent checks, no retraining:

  1. BLEND: sweep alpha in  alpha*IDW + (1-alpha)*diffusion.  If the best alpha
     is 1.0, the model adds nothing on top of IDW and residual learning has
     nothing to learn.  If an interior alpha wins, the errors are partly
     independent and residual learning has headroom.

  2. RESIDUAL CORRELATION: corr( truth-IDW , diffusion-IDW ).  This is the
     quantity a residual model would have to predict.  Near zero means the
     model has no signal about where IDW is wrong.

Alpha is swept on VAL and the winner reported on TEST.
"""
import sys, argparse, numpy as np, torch
sys.path.insert(0, 'res_stad')
from train_fixed_montage import (SEED4STADDataset, create_split,
                                 compute_sr_metrics, load_mae_from_kfold,
                                 get_seed4_channel_indices)
from diffusion.stad_model import STADModel

SEED_IV_CHANNELS = (
    "FP1","FPZ","FP2","AF3","AF4","F7","F5","F3","F1","FZ","F2","F4","F6","F8",
    "FT7","FC5","FC3","FC1","FCZ","FC2","FC4","FC6","FT8","T7","C5","C3","C1",
    "CZ","C2","C4","C6","T8","TP7","CP5","CP3","CP1","CPZ","CP2","CP4","CP6",
    "TP8","P7","P5","P3","P1","PZ","P2","P4","P6","P8","PO7","PO5","PO3","POZ",
    "PO4","PO6","PO8","CB1","O1","OZ","O2","CB2")
_ALIAS = {"CB1":"I1","CB2":"I2"}
_FIX = {"Fp1":"Fp1","Fpz":"Fpz","Fp2":"Fp2","Af3":"AF3","Af4":"AF4","Ft7":"FT7",
    "Fc5":"FC5","Fc3":"FC3","Fc1":"FC1","Fcz":"FCz","Fc2":"FC2","Fc4":"FC4",
    "Fc6":"FC6","Ft8":"FT8","Tp7":"TP7","Cp5":"CP5","Cp3":"CP3","Cp1":"CP1",
    "Cpz":"CPz","Cp2":"CP2","Cp4":"CP4","Cp6":"CP6","Tp8":"TP8","Po7":"PO7",
    "Po5":"PO5","Po3":"PO3","Poz":"POz","Po4":"PO4","Po6":"PO6","Po8":"PO8",
    "I1":"I1","I2":"I2","Oz":"Oz"}
def mne_names():
    out=[]
    for ch in SEED_IV_CHANNELS:
        c=_ALIAS.get(ch.upper(),ch); c=c[0].upper()+c[1:].lower() if len(c)>1 else c.upper()
        out.append(_FIX.get(c,c))
    return out

p = argparse.ArgumentParser()
p.add_argument('--data_path', default='outputs/eeg_processed_data')
p.add_argument('--mae',  default='outputs/mae62/fold_0/best_model.pth')
p.add_argument('--stad', default='outputs/stad_fixed/best_stad_model.pth')
p.add_argument('--hr_channels', type=int, default=62)
p.add_argument('--n', type=int, default=512)
p.add_argument('--test_fold', type=int, default=0)
a = p.parse_args()

def perchan(pred, targ, eps=1e-8):
    p_=pred-pred.mean(-1,keepdim=True); t_=targ-targ.mean(-1,keepdim=True)
    num=(p_*t_).sum(-1)
    den=torch.sqrt((p_.pow(2).sum(-1)+eps)*(t_.pow(2).sum(-1)+eps))
    return (num/den).mean().item()

dev='cuda' if torch.cuda.is_available() else 'cpu'
splits=create_split(a.data_path,n_folds=5,test_fold=a.test_fold)
mae,mcfg=load_mae_from_kfold(a.mae,device=dev,freeze_encoder=True)
probe=SEED4STADDataset(a.data_path,splits['val'],hr_channels=a.hr_channels)
hr0=next(iter(torch.utils.data.DataLoader(probe,batch_size=8)))['hr'].to(dev)
with torch.no_grad(): l0,_,_=mae.forward_encoder(hr0,mask_ratio=0.0)
model=STADModel(mae_encoder=mae,lr_channels=16,hr_channels=mcfg['in_chans'],
    sr_channels=62,latent_dim=mcfg['embed_dim'],num_patches=l0.shape[1]-1,
    lr_channel_indices=probe.lr_indices,device=dev).to(dev)
ck=torch.load(a.stad,map_location=dev,weights_only=False)
miss,_=model.load_state_dict(ck.get('model_state_dict',ck.get('model',ck)),strict=False)
assert not [k for k in miss if not k.startswith('mae_encoder.')],miss
model.eval()

import mne; mne.set_log_level('ERROR')
names=mne_names()
chpos=mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
low={k.lower():v for k,v in chpos.items()}
pos=np.stack([low[n.lower()] for n in names]); pos=pos/np.abs(pos).max()
lr_idx=np.asarray(get_seed4_channel_indices(16),dtype=int)
d=np.linalg.norm(pos[:,None,:]-pos[lr_idx][None,:,:],axis=-1)
k=4; order=np.argsort(d,axis=1)[:,:k]
w=1.0/np.maximum(np.take_along_axis(d,order,axis=1),1e-6); w=w/w.sum(1,keepdims=True)
wt=torch.tensor(w,device=dev,dtype=torch.float32)
ot=torch.tensor(order,device=dev,dtype=torch.long)

def collect(split):
    ds=SEED4STADDataset(a.data_path,splits[split],hr_channels=a.hr_channels)
    dl=torch.utils.data.DataLoader(ds,batch_size=32,shuffle=False)
    P,I,T=[],[],[]
    seen=0
    for b in dl:
        torch.manual_seed(0)
        sr=b['sr'].to(dev)
        with torch.no_grad():
            dif=model.sample_sr_oneshot(b['lr'].to(dev),t_start=900,n_samples=8)
        idw=(sr[:,lr_idx,:][:,ot.reshape(-1),:].reshape(sr.shape[0],62,k,-1)
             *wt[None,:,:,None]).sum(2)
        P.append(dif.float()); I.append(idw.float()); T.append(sr.float())
        seen+=sr.shape[0]
        if seen>=a.n: break
    return torch.cat(P),torch.cat(I),torch.cat(T)

print("collecting val...");  Pv,Iv,Tv = collect('val')
print("collecting test..."); Pt,It,Tt = collect('test')

print(f"\n--- 1. BLEND SWEEP  alpha*IDW + (1-alpha)*diffusion ---")
print(f"{'alpha':>7} {'VAL PCC_chan':>14} {'TEST PCC_chan':>15}")
best_a, best_v = None, -9
for al in [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,1.0]:
    v=perchan(al*Iv+(1-al)*Pv, Tv); t=perchan(al*It+(1-al)*Pt, Tt)
    mark=""
    if v>best_v: best_v,best_a=v,al; mark=""
    print(f"{al:7.2f} {v:14.4f} {t:15.4f}")
print(f"\nbest alpha on VAL = {best_a:.2f}")
print(f"  -> TEST PCC_chan at that alpha: {perchan(best_a*It+(1-best_a)*Pt,Tt):.4f}")
print(f"  -> TEST PCC_chan pure IDW     : {perchan(It,Tt):.4f}")

print(f"\n--- 2. RESIDUAL CORRELATION (what a residual model must predict) ---")
def rescorr(P,I,T,eps=1e-8):
    true_res=(T-I); pred_res=(P-I)
    a_=true_res-true_res.mean(-1,keepdim=True); b_=pred_res-pred_res.mean(-1,keepdim=True)
    num=(a_*b_).sum(-1)
    den=torch.sqrt((a_.pow(2).sum(-1)+eps)*(b_.pow(2).sum(-1)+eps))
    return (num/den).mean().item()
print(f"  corr(truth-IDW, diffusion-IDW)  VAL {rescorr(Pv,Iv,Tv):+.4f}   "
      f"TEST {rescorr(Pt,It,Tt):+.4f}")
print("\n  near 0  -> model has no information about IDW's errors; Fix A will")
print("             learn to output ~zero and the retrain is not worth it.")
print("  clearly>0 -> residual learning has real headroom.")
