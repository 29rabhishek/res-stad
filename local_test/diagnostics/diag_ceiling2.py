"""ORACLE test: what does the pipeline produce if the diffusion is PERFECT?

Feed the ground-truth latent (encode_sr of the real 62ch target) straight into
decode_latent_to_sr.  That is exactly what a diffusion model with zero error
would hand the decoder, so the result is the architecture's hard ceiling.

If the ceiling is below IDW (0.8385 per-channel), no improvement to the
denoiser can ever beat interpolation -- the autoencoder, not the diffusion,
is the binding constraint.
"""
import sys, argparse, numpy as np, torch
sys.path.insert(0, 'res_stad')
from train_fixed_montage import (SEED4STADDataset, create_split,
                                 compute_sr_metrics, load_mae_from_kfold,
                                 get_seed4_channel_indices)
from diffusion.stad_model import STADModel

SEED_IV_CHANNELS=("FP1","FPZ","FP2","AF3","AF4","F7","F5","F3","F1","FZ","F2",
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
p.add_argument('--stad',default='outputs/stad_fixed/best_stad_model.pth')
p.add_argument('--n',type=int,default=512)
p.add_argument('--split',default='test')
a=p.parse_args()

def perchan(x,y,eps=1e-8):
    a_=x-x.mean(-1,keepdim=True); b_=y-y.mean(-1,keepdim=True)
    return ((a_*b_).sum(-1)/torch.sqrt((a_.pow(2).sum(-1)+eps)*(b_.pow(2).sum(-1)+eps))).mean().item()

dev='cuda' if torch.cuda.is_available() else 'cpu'
splits=create_split(a.data_path,n_folds=5,test_fold=0)
ds=SEED4STADDataset(a.data_path,splits[a.split],hr_channels=62)
mae,mcfg=load_mae_from_kfold(a.mae,device=dev,freeze_encoder=True)
hr0=next(iter(torch.utils.data.DataLoader(ds,batch_size=8)))['hr'].to(dev)
with torch.no_grad(): l0,_,_=mae.forward_encoder(hr0,mask_ratio=0.0)
model=STADModel(mae_encoder=mae,lr_channels=16,hr_channels=mcfg['in_chans'],
    sr_channels=62,latent_dim=mcfg['embed_dim'],num_patches=l0.shape[1]-1,
    lr_channel_indices=ds.lr_indices,device=dev).to(dev)
ck=torch.load(a.stad,map_location=dev,weights_only=False)
miss,_=model.load_state_dict(ck.get('model_state_dict',ck.get('model',ck)),strict=False)
assert not [k for k in miss if not k.startswith('mae_encoder.')],miss
model.eval()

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

dl=torch.utils.data.DataLoader(ds,batch_size=32,shuffle=False)
res={'oracle':[], 'model':[], 'idw':[], 'res_oracle':[]}
seen=0
for b in dl:
    torch.manual_seed(0)
    sr=b['sr'].to(dev).float(); lr=b['lr'].to(dev).float()
    idw=(sr[:,lr_idx,:][:,ot.reshape(-1),:].reshape(sr.shape[0],62,k,-1)
         *wt[None,:,:,None]).sum(2)
    with torch.no_grad():
        z_true=model.encode_sr(sr)                       # perfect diffusion output
        oracle=model.decode_latent_to_sr(z_true, lr)     # architecture ceiling
        pred=model.sample_sr_oneshot(lr,t_start=900,n_samples=8)
    idw=(sr[:,lr_idx,:][:,ot.reshape(-1),:].reshape(sr.shape[0],62,k,-1)
         *wt[None,:,:,None]).sum(2)
    with torch.no_grad():
        z_res = model.encode_sr(sr - idw)
        res_oracle = model.decode_latent_to_sr(z_res, lr) + idw
    res['res_oracle'].append(perchan(res_oracle,sr))
    res['oracle'].append(perchan(oracle,sr))
    res['model'].append(perchan(pred,sr))
    res['idw'].append(perchan(idw,sr))
    seen+=sr.shape[0]
    if seen>=a.n: break

ro=float(np.mean(res['res_oracle']))
o=float(np.mean(res['oracle'])); m=float(np.mean(res['model'])); i=float(np.mean(res['idw']))
print(f"\nsplit={a.split}  n={seen}   (per-channel PCC)")
print("-"*58)
print(f"  ORACLE  (perfect diffusion, true latent decoded)   {o:.4f}")
print(f"  actual  diffusion one-shot t=900 K=8               {m:.4f}")
print(f"  IDW     (k=4, no learning at all)                  {i:.4f}")
print(f"  RESIDUAL ORACLE (perfect residual + IDW)           {ro:.4f}")
print("-"*58)
print(f"  model reaches {100*m/o:.1f}% of the architecture ceiling")
if o < i:
    print(f"\n  CEILING ({o:.4f}) IS BELOW IDW ({i:.4f}).")
    print("  Even a diffusion model with ZERO error cannot match IDW through")
    print("  this autoencoder.  The MAE is the binding constraint, not the")
    print("  denoiser.  Improving the diffusion cannot fix this.")
else:
    print(f"\n  Ceiling exceeds IDW -- headroom exists in the denoiser.")
