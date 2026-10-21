"""Can the frozen MAE represent RESIDUALS at all?

The MAE was pretrained on raw 62ch EEG.  Residuals (y - IDW) are near-zero-mean,
high-frequency and much lower amplitude.  If the frozen encoder/decoder cannot
round-trip them, a residual retrain fails for a reason unrelated to whether
residual learning works.  Run this BEFORE committing 18 GPU-hours.

Compares MAE encode->decode reconstruction on raw signal vs on residual.
"""
import sys, argparse, numpy as np, torch
sys.path.insert(0, 'res_stad')
from train_fixed_montage import (SEED4STADDataset, create_split,
                                 load_mae_from_kfold, get_seed4_channel_indices)

SEED_IV_CHANNELS = ("FP1","FPZ","FP2","AF3","AF4","F7","F5","F3","F1","FZ","F2",
 "F4","F6","F8","FT7","FC5","FC3","FC1","FCZ","FC2","FC4","FC6","FT8","T7","C5",
 "C3","C1","CZ","C2","C4","C6","T8","TP7","CP5","CP3","CP1","CPZ","CP2","CP4",
 "CP6","TP8","P7","P5","P3","P1","PZ","P2","P4","P6","P8","PO7","PO5","PO3",
 "POZ","PO4","PO6","PO8","CB1","O1","OZ","O2","CB2")
_ALIAS={"CB1":"I1","CB2":"I2"}
_FIX={"Fp1":"Fp1","Fpz":"Fpz","Fp2":"Fp2","Af3":"AF3","Af4":"AF4","Ft7":"FT7",
 "Fc5":"FC5","Fc3":"FC3","Fc1":"FC1","Fcz":"FCz","Fc2":"FC2","Fc4":"FC4",
 "Fc6":"FC6","Ft8":"FT8","Tp7":"TP7","Cp5":"CP5","Cp3":"CP3","Cp1":"CP1",
 "Cpz":"CPz","Cp2":"CP2","Cp4":"CP4","Cp6":"CP6","Tp8":"TP8","Po7":"PO7",
 "Po5":"PO5","Po3":"PO3","Poz":"POz","Po4":"PO4","Po6":"PO6","Po8":"PO8",
 "I1":"I1","I2":"I2","Oz":"Oz"}
def mne_names():
    o=[]
    for ch in SEED_IV_CHANNELS:
        c=_ALIAS.get(ch.upper(),ch); c=c[0].upper()+c[1:].lower() if len(c)>1 else c.upper()
        o.append(_FIX.get(c,c))
    return o

p=argparse.ArgumentParser()
p.add_argument('--data_path',default='outputs/eeg_processed_data')
p.add_argument('--mae',default='outputs/mae62/fold_0/best_model.pth')
p.add_argument('--n',type=int,default=256)
a=p.parse_args()

dev='cuda' if torch.cuda.is_available() else 'cpu'
splits=create_split(a.data_path,n_folds=5,test_fold=0)
ds=SEED4STADDataset(a.data_path,splits['val'],hr_channels=62)
mae,_=load_mae_from_kfold(a.mae,device=dev,freeze_encoder=True); mae.eval()

import mne; mne.set_log_level('ERROR')
names=mne_names()
cp=mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
low={k.lower():v for k,v in cp.items()}
pos=np.stack([low[n.lower()] for n in names]); pos=pos/np.abs(pos).max()
lr_idx=np.asarray(get_seed4_channel_indices(16),dtype=int)
d=np.linalg.norm(pos[:,None,:]-pos[lr_idx][None,:,:],axis=-1)
k=4; order=np.argsort(d,axis=1)[:,:k]
w=1.0/np.maximum(np.take_along_axis(d,order,axis=1),1e-6); w=w/w.sum(1,keepdims=True)
wt=torch.tensor(w,device=dev,dtype=torch.float32); ot=torch.tensor(order,device=dev)

def pcc(x,y,eps=1e-8):
    a_=x-x.mean(-1,keepdim=True); b_=y-y.mean(-1,keepdim=True)
    return ((a_*b_).sum(-1)/torch.sqrt((a_.pow(2).sum(-1)+eps)*(b_.pow(2).sum(-1)+eps))).mean().item()

def roundtrip(x):
    """encode -> decode through the frozen MAE."""
    with torch.no_grad():
        lat,_,ids = mae.forward_encoder(x, mask_ratio=0.0)
        out = mae.forward_decoder(lat, ids)
    if out.shape != x.shape:
        out = out[..., :x.shape[-1]]
        if out.shape[1] != x.shape[1]: out = out.transpose(1,2)[..., :x.shape[-1]]
    return out

dl=torch.utils.data.DataLoader(ds,batch_size=32,shuffle=False)
raw_p, res_p, scale = [], [], []
seen=0
for b in dl:
    sr=b['sr'].to(dev).float()
    idw=(sr[:,lr_idx,:][:,ot.reshape(-1),:].reshape(sr.shape[0],62,k,-1)
         *wt[None,:,:,None]).sum(2)
    res=sr-idw
    try:
        raw_p.append(pcc(roundtrip(sr), sr))
        res_p.append(pcc(roundtrip(res), res))
    except Exception as e:
        print(f"decoder call failed: {type(e).__name__}: {e}")
        print("inspect mae.forward_decoder signature and adapt roundtrip()")
        sys.exit(1)
    scale.append((float(sr.std()), float(res.std())))
    seen+=sr.shape[0]
    if seen>=a.n: break

rs=float(np.mean([s[0] for s in scale])); ds_=float(np.mean([s[1] for s in scale]))
print(f"\n  signal std   {rs:.4f}")
print(f"  residual std {ds_:.4f}   ({ds_/rs:.2f}x the signal)")
print(f"\n  MAE round-trip PCC on RAW signal : {float(np.mean(raw_p)):.4f}")
print(f"  MAE round-trip PCC on RESIDUAL   : {float(np.mean(res_p)):.4f}")
print("\n  If the residual round-trip is far below the raw one, the frozen MAE")
print("  cannot represent residuals -- unfreeze it (--unfreeze_mae_epoch 0) or")
print("  pretrain a residual MAE first, otherwise the retrain tests the wrong thing.")
