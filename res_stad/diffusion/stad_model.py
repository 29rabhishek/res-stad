import torch
import torch.nn as nn
from diffusion.spatio_temporal_condition import SpatioTemporalConditionModule
from diffusion.mtd_dreamdiff import MultiScaleTransformerDenoisingModule
from diffusion.diffusion_scheduler import DDPMScheduler
import numpy as np
import warnings

class STADModel(nn.Module):
    """
    CORRECT STAD Implementation (Following LocalizeMI Architecture)
    
    Super-resolution happens through:
    1. SR (62ch) → project to 31ch → MAE encode → latents
    2. Add noise to latents (diffusion forward)
    3. MTD denoises using LR (16ch) conditioning ← SUPER-RESOLUTION HAPPENS HERE
    4. MAE decode → 31ch → upsample to 62ch
    """
    def __init__(
        self,
        mae_encoder,
        lr_channels=16,
        hr_channels=31,  # MAE was trained on this
        sr_channels=62,  # Target output
        latent_dim=768,
        num_patches=None,   # derived from seq_len // patch_size
        stc_embed_dim=256,
        mtd_layers=6,
        mtd_heads=16,
        diffusion_steps=1000,
        diffusion_schedule='cosine',
        lr_channel_indices=None,
        seq_len=None,        # FIX #6: window length in samples; derived if None
        patch_size=8,
        device='cuda',
        channel_positions=None,  # (C, >=2) full-montage coords in data order; None = SEED-IV
        latent_scale=1.0,        # 1/sigma of the MAE latent; see the note below
    ):
        super().__init__()

        self.mae_encoder = mae_encoder
        # LATENT SCALE.  The diffusion adds unit-variance noise, so the latent
        # should have unit variance too; MAE latents measured std 0.1302
        # (SEED-IV) and would otherwise sit far below the noise floor for most
        # of the schedule.  Two rules keep this from silently corrupting
        # results:
        #   * the DEFAULT IS 1.0, i.e. no scaling, because every checkpoint
        #     trained before this existed was trained unscaled.  Pass the
        #     measured 1/sigma explicitly to train a scaled model, and measure
        #     it for the MAE and the TARGET you are actually using -- the
        #     residual (sr - anchor) has a different sigma from sr.
        #   * it is a BUFFER, so it is written into state_dict() and read back
        #     by load_state_dict().  A checkpoint therefore carries the scale
        #     it was trained with, and every evaluator picks it up without
        #     needing a matching command-line flag.
        self.register_buffer('latent_scale',
                             torch.tensor(float(latent_scale), dtype=torch.float32))
        self.lr_channels = lr_channels
        self.hr_channels = hr_channels
        self.sr_channels = sr_channels
        self.latent_dim = latent_dim
        # FIX #6: window length is a property of the data, not a constant.
        # SEED-IV at its documented 200 Hz gives 800 samples for a 4 s window,
        # not the 1000 that a 250 Hz assumption implies.  Deriving both from
        # the encoder means a rate change cannot leave a stale shape behind.
        if seq_len is None:
            seq_len = getattr(mae_encoder, 'time_len', None)
            if seq_len is None:
                seq_len = 800
                warnings.warn(
                    "seq_len not given and the MAE exposes no time_len; "
                    "defaulting to 800 (4 s at SEED-IV's 200 Hz). Pass "
                    "seq_len explicitly if your windows differ.",
                    RuntimeWarning)
        self.seq_len = int(seq_len)
        self.patch_size = int(patch_size)

        derived_patches = self.seq_len // self.patch_size
        if num_patches is None:
            num_patches = derived_patches
        elif num_patches != derived_patches:
            raise ValueError(
                f"num_patches={num_patches} contradicts seq_len={self.seq_len} "
                f"with patch_size={self.patch_size}, which gives "
                f"{derived_patches}. Leave num_patches=None to derive it."
            )
        self.num_patches = num_patches
        self.device = device
        self.diffusion_schedule = diffusion_schedule
        self.lr_channel_indices = lr_channel_indices
        
        # ✅ 1. STC: Extract conditioning from LR (16 channels)
        self.stc = SpatioTemporalConditionModule(
            n_channels=lr_channels,
            seq_len=self.seq_len,
            embed_dim=latent_dim,  # Match MTD's expected cond_dim (768)
            n_harmonics=8,
            patch_size=8,
            n_transformer_layers=4,
            n_heads=8,
            dropout=0.1
        )
        
        # ✅ 2. MTD: Denoise SR latents using LR conditioning
        # THIS IS WHERE SUPER-RESOLUTION HAPPENS!
        self.mtd = MultiScaleTransformerDenoisingModule(
            num_patches=num_patches,
            latent_dim=latent_dim,
            n_layers=mtd_layers,
            n_heads=mtd_heads,
            dropout=0.1
        )
        
        # ✅ 3. Diffusion scheduler
        self.scheduler = DDPMScheduler(
            num_train_timesteps=diffusion_steps,
            beta_schedule=diffusion_schedule,
            beta_start=0.0001,
            beta_end=0.02
        )

        # Real SEED-IV electrode positions (downsampled to LR channel count to match dataset indices)
        self.channel_positions = channel_positions
        lr_positions = self._create_seed4_positions(lr_channels, channel_indices=lr_channel_indices)
        self.register_buffer('lr_positions', torch.tensor(lr_positions, dtype=torch.float32))
        
        # ✅ 4. Channel projection: SR (62ch) → HR (31ch) for MAE encoding
        self.sr_to_hr_projection = nn.Conv1d(
            sr_channels, hr_channels, kernel_size=1, bias=False
        )
        
        # ✅ 5. Channel upsampling: HR (31ch) → SR (62ch) after MAE decoding
        # Following LocalizeMI implementation
        self.hr_to_sr_upsampler = nn.Sequential(
            nn.Identity(),
            nn.Conv1d(hr_channels, sr_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(sr_channels),
            nn.GELU(),
            nn.Conv1d(sr_channels, sr_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(sr_channels * 2),
            nn.GELU(),
            nn.Conv1d(sr_channels * 2, sr_channels, kernel_size=1),
        )
        
        print(f"\n✅ STAD Model (Correct Architecture):")
        print(f"   LR channels: {lr_channels} → STC → conditioning")
        print(f"   SR channels: {sr_channels} → project → {hr_channels} → MAE → latents")
        print(f"   MTD: Denoises SR latents using LR conditioning")
        print(f"   Diffusion schedule: {diffusion_schedule}")
        print(f"   Output: {hr_channels} → upsample → {sr_channels}")
        print(f"\n   STC params: {sum(p.numel() for p in self.stc.parameters()):,}")
        print(f"   MTD params: {sum(p.numel() for p in self.mtd.parameters()):,}")
        print(f"   MAE (frozen): {sum(p.numel() for p in self.mae_encoder.parameters() if not p.requires_grad):,}")
        print(f"   Latent scale: {float(self.latent_scale):.4f}"
              f"{' (none)' if float(self.latent_scale) == 1.0 else ''}")
        self._sync_x0_clip()

    # -- latent scale bookkeeping -------------------------------------------
    # The x0 guards were sized for an UNSCALED latent (std ~0.13), where a
    # bound of 10 is ~77 sigma and therefore inert.  At std ~1.0 a fixed 10
    # becomes a 10-sigma bound that clips real latents (measured abs-max 1.84
    # unscaled = 14.1 at scale 7.68), so the bound has to follow the scale.
    X0_CLIP_SIGMA = 10.0

    def _x0_clip(self):
        return self.X0_CLIP_SIGMA * float(self.latent_scale)

    def _sync_x0_clip(self):
        self.scheduler.clip_x0 = self._x0_clip()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load weights, taking the latent scale from the checkpoint.

        A checkpoint saved before latent scaling existed has no `latent_scale`
        key.  Those models were trained unscaled, so 1.0 is substituted rather
        than letting the key show up as missing -- several callers assert that
        nothing is missing, and more importantly the alternative is to keep
        whatever scale the constructor happened to default to, which would
        silently re-interpret every earlier result.
        """
        if 'latent_scale' not in state_dict:
            state_dict = dict(state_dict)
            state_dict['latent_scale'] = torch.tensor(1.0, dtype=torch.float32)
            warnings.warn(
                "checkpoint has no 'latent_scale'; it predates latent scaling "
                "and was trained unscaled, so latent_scale=1.0 is assumed.",
                RuntimeWarning)
        out = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._sync_x0_clip()
        return out

    def _create_standard_positions(self, n_channels):
        """Create standard 2D electrode positions for graph harmonics"""
        positions = []
        rows = int(np.ceil(np.sqrt(n_channels)))
        for i in range(n_channels):
            x = (i % rows) / (rows - 1) if rows > 1 else 0.5
            y = (i // rows) / (rows - 1) if rows > 1 else 0.5
            positions.append([x, y])
        return np.array(positions)

    def _create_seed4_positions(self, n_channels, channel_indices=None):
        """
        Build SEED-IV channel coordinates from MNE standard_1005 montage.
        Uses SEED-IV channel ordering and maps CB1/CB2 -> I1/I2.
        """
        seed4_mne_names = [
            'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz',
            'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2',
            'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4',
            'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6',
            'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8',
            'PO7', 'PO5', 'PO3', 'POz', 'PO4', 'PO6', 'PO8', 'I1', 'O1', 'Oz',
            'O2', 'I2'
        ]

        if getattr(self, 'channel_positions', None) is not None:
            # Another dataset (DEAP, Localize-MI): coordinates come from its
            # NPZ.  2-D (x, y), scaled like the SEED-IV branch.
            full_positions = np.asarray(self.channel_positions, dtype=np.float32)[:, :2]
            full_positions = full_positions / np.max(np.abs(full_positions))
            if channel_indices is None:
                raise ValueError("channel_positions requires lr_channel_indices")
            channel_indices = np.asarray(channel_indices, dtype=int)
            if len(channel_indices) != n_channels:
                raise ValueError(f"Expected {n_channels} channel indices, got {len(channel_indices)}")
            return full_positions[channel_indices]

        try:
            import mne
            montage = mne.channels.make_standard_montage('standard_1005')
            ch_pos = montage.get_positions()['ch_pos']

            full_positions = []
            for name in seed4_mne_names:
                if name not in ch_pos:
                    raise KeyError(f"Channel {name} not found in standard_1005 montage")
                xyz = ch_pos[name]
                full_positions.append([xyz[0], xyz[1]])

            full_positions = np.array(full_positions, dtype=np.float32)
            scale = np.max(np.abs(full_positions))
            if scale > 0:
                full_positions = full_positions / scale

            if channel_indices is not None:
                channel_indices = np.asarray(channel_indices, dtype=int)
                if len(channel_indices) != n_channels:
                    raise ValueError(
                        f"Expected {n_channels} channel indices, got {len(channel_indices)}"
                    )
                return full_positions[channel_indices]

            if n_channels == len(full_positions):
                return full_positions

            # Match dataset channel downsampling strategy (linspace index selection).
            indices = np.linspace(0, len(full_positions) - 1, n_channels, dtype=int)
            return full_positions[indices]

        except Exception as exc:
            warnings.warn(
                f"Falling back to synthetic grid positions because real SEED-IV coordinates "
                f"could not be loaded: {exc}"
            )
            return self._create_standard_positions(n_channels)
    
    def encode_sr(self, sr_eeg):
        """
        Encode SR EEG to latent space.
        
        Args:
            sr_eeg: (B, 62, T) - Super-resolution EEG
        Returns:
            latents: (B, n_patches, latent_dim) - Latent representations
        """
        # Project SR to HR space for MAE compatibility
        hr_projected = self.sr_to_hr_projection(sr_eeg)  # (B, 31, T)
        
        # Encode using pretrained MAE
        self.mae_encoder.eval()
        with torch.no_grad():
            latents, _, _ = self.mae_encoder.forward_encoder(hr_projected, mask_ratio=0.0)
            latents = latents[:, 1:, :]  # Remove CLS token → (B, n_patches, latent_dim)
        
        # Scale latent to match unit Gaussian diffusion noise schedule
        return latents * self.latent_scale
    
    def decode_latent_to_sr(self, latents, lr_eeg=None):
        """
        Decode latents back to SR EEG (Following LocalizeMI architecture).
        
        Args:
            latents: (B, n_patches, latent_dim) - Clean latents from diffusion
            lr_eeg: (B, 16, T) - For target length (optional)
        Returns:
            sr_eeg: (B, 62, T) - Super-resolution EEG
        """
        B = latents.size(0)
        target_len = lr_eeg.size(-1) if lr_eeg is not None else self.seq_len
        
        # Unscale latents back to MAE decoder range
        latents_unscaled = latents / self.latent_scale
        
        # Add CLS token for MAE decoder
        cls_token = self.mae_encoder.cls_token.expand(B, -1, -1)
        latents_with_cls = torch.cat([cls_token, latents_unscaled], dim=1)
        
        # Decode through MAE
        # FIX: ids_restore un-shuffles the patch order inside the decoder,
        # via torch.gather.  Passing ZEROS makes gather take patch 0 for every
        # position, so the decoder saw a degenerate ordering on every decode.
        # Measured on a trained MAE: correct ordering reconstructs at PCC
        # 0.7560, all-zeros at 0.0457.  Diffused latents carry no shuffle to
        # undo, so the identity ordering is correct here.
        ids_restore = (torch.arange(self.num_patches, device=latents.device)
                       .unsqueeze(0).expand(B, -1))
        hr_patches = self.mae_encoder.forward_decoder(latents_with_cls, ids_restore)  # (B, n_patches, C*patch_size)
        
        # Unpatchify to spatial domain
        hr_eeg = self.mae_encoder.unpatchify(hr_patches)  # (B, 31, T)
        
        # Resize if needed
        if hr_eeg.size(-1) != target_len:
            hr_eeg = torch.nn.functional.interpolate(
                hr_eeg, size=target_len, mode='linear', align_corners=False
            )
        
        # Upsample channels: 31 → 62
        sr_eeg = self.hr_to_sr_upsampler(hr_eeg)  # (B, 62, T)
        
        return sr_eeg
    
    def forward(self, lr_eeg, hr_eeg, sr_eeg, bad_channel_mask=None, base=None):
        """
        Training forward pass.
        
        Args:
            lr_eeg: (B, 16, T) - Low-resolution input for conditioning
            hr_eeg: (B, 31, T) - Not used (kept for compatibility)
            sr_eeg: (B, 62, T) - Super-resolution TARGET
        
        Returns:
            loss: Diffusion denoising loss
            pred_sr: Predicted SR reconstruction (for monitoring)
        """
        B = lr_eeg.shape[0]
        
        # FIX #2: Zero out bad channels so the diffusion model doesn't
        # learn from corrupted sensor data.  The model will rely on its
        # spatial graph to impute these channels via generative inference.
        # FIX #2: the mask is handed to the STC, which substitutes a learned
        # "missing" token.  Zeroing here instead would encode absence as the
        # post-normalisation mean -- indistinguishable from a quiet channel.
        stc_bad_mask = (
            bad_channel_mask.float().to(lr_eeg.device)
            if bad_channel_mask is not None else None
        )
        
        # ============================================================
        # 1. Encode SR to latent space
        # ============================================================
        # RESIDUAL TARGET: with `base` (e.g. IDW), the diffusion models
        # (sr_eeg - base) instead of sr_eeg, so capacity is not spent
        # reproducing the smooth spatial component IDW already computes.
        # Measured ceilings (per-channel PCC, SEED-IV test): raw target
        # 0.8625, residual target 0.8924, IDW alone 0.8482.
        target = sr_eeg if base is None else sr_eeg - base
        sr_latents = self.encode_sr(target)  # (B, n_patches, latent_dim)
        
        # ============================================================
        # 2. Get LR conditioning from STC
        # ============================================================
        chan_pos = self.lr_positions.unsqueeze(0).expand(B, -1, -1).to(self.device)
        
        # Sample timesteps
        timesteps = torch.randint(
            0, self.scheduler.num_train_timesteps, (B,),
            device=self.device
        ).long()
        
        # Extract conditioning
        cond_tokens, cond_pooled = self.stc(
            x=lr_eeg,
            chan_pos=chan_pos,
            t_steps=timesteps,
            bad_mask=stc_bad_mask
        )
        
        # ============================================================
        # 3. Diffusion forward process: Add noise to SR latents
        # ============================================================
        noise = torch.randn_like(sr_latents)
        noisy_latents = self.scheduler.add_noise(sr_latents, noise, timesteps)
        
        # ============================================================
        # 4. MTD: Predict noise (THIS IS WHERE SUPER-RESOLUTION HAPPENS!)
        # ============================================================
        pred_noise = self.mtd(
            zt=noisy_latents,
            t_steps=timesteps,
            cond_tokens=cond_tokens,
            cond_pooled=cond_pooled
        )
        
        # ============================================================
        # 5. Compute diffusion loss
        # ============================================================
        loss = nn.functional.mse_loss(pred_noise, noise)
        
        # ============================================================
        # 6. Reconstruct SR from denoised latents
        # ============================================================
        # Predict clean latent x0 from xt and predicted noise (DDPM parameterization).
        alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)
        alpha_bar_t = alphas_cumprod[timesteps].view(B, 1, 1)
        alpha_bar_t = torch.clamp(alpha_bar_t, min=1e-4, max=1.0)
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)

        pred_x0_latents = (
            noisy_latents - sqrt_one_minus_alpha_bar_t * pred_noise
        ) / (sqrt_alpha_bar_t + 1e-8)
        _clip = self._x0_clip()   # follows latent_scale; see _sync_x0_clip
        pred_x0_latents = torch.nan_to_num(pred_x0_latents, nan=0.0, posinf=_clip, neginf=-_clip)
        pred_x0_latents = torch.clamp(pred_x0_latents, min=-_clip, max=_clip)

        # Decode in FP32 to avoid AMP overflow in MAE decoder/upsampler path.
        with torch.amp.autocast(device_type='cuda', enabled=False):
            pred_sr = self.decode_latent_to_sr(pred_x0_latents.float(), lr_eeg.float())

        pred_sr = torch.nan_to_num(pred_sr, nan=0.0, posinf=1e3, neginf=-1e3)
        if base is not None:
            pred_sr = pred_sr + base   # back to signal space for the SR/MFE losses

        return loss, pred_sr
    
    def forward_with_intermediate_mfe(self, lr_eeg, hr_eeg, sr_eeg, bad_channel_mask=None, n_intermediate=2):
        """
        FIX #4: Training forward pass that also returns intermediate x0
        predictions for MFE grading at multiple diffusion timesteps.
        
        Args:
            lr_eeg: (B, 16, T)
            hr_eeg: (B, 31, T) - Not used
            sr_eeg: (B, 62, T) - Target
            bad_channel_mask: (B, C_lr) boolean mask (optional)
            n_intermediate: number of extra intermediate predictions
        
        Returns:
            loss: Diffusion denoising loss
            pred_sr: Final predicted SR (same as forward())
            intermediate_srs: list of (pred_sr_i, weight_i) at intermediate timesteps
        """
        B = lr_eeg.shape[0]
        
        # Apply bad-channel mask
        # FIX #2 (consistency): all paths must use the SAME mechanism.
        # Zeroing encodes "missing" as the post-normalisation mean, which is
        # indistinguishable from a quiet channel.  The STC substitutes a
        # learned missing_token instead.  forward() already did this; this
        # path did not, so training and generation disagreed about what a bad
        # channel looks like.
        stc_bad_mask = (
            bad_channel_mask.float().to(lr_eeg.device)
            if bad_channel_mask is not None else None
        )
        
        # Encode SR to latent space
        sr_latents = self.encode_sr(sr_eeg)
        
        # Get LR conditioning from STC
        chan_pos = self.lr_positions.unsqueeze(0).expand(B, -1, -1).to(self.device)
        
        # Sample primary timestep
        timesteps = torch.randint(
            0, self.scheduler.num_train_timesteps, (B,),
            device=self.device
        ).long()
        
        cond_tokens, cond_pooled = self.stc(
            x=lr_eeg, chan_pos=chan_pos, t_steps=timesteps,
            bad_mask=stc_bad_mask
        )
        
        # Diffusion forward: add noise
        noise = torch.randn_like(sr_latents)
        noisy_latents = self.scheduler.add_noise(sr_latents, noise, timesteps)
        
        # MTD: predict noise
        pred_noise = self.mtd(
            zt=noisy_latents, t_steps=timesteps,
            cond_tokens=cond_tokens, cond_pooled=cond_pooled
        )
        
        # Diffusion loss
        loss = nn.functional.mse_loss(pred_noise, noise)
        
        # Decode primary prediction
        alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)
        alpha_bar_t = alphas_cumprod[timesteps].view(B, 1, 1)
        alpha_bar_t = torch.clamp(alpha_bar_t, min=1e-4, max=1.0)
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)
        
        pred_x0_latents = (
            noisy_latents - sqrt_one_minus_alpha_bar_t * pred_noise
        ) / (sqrt_alpha_bar_t + 1e-8)
        _clip = self._x0_clip()   # follows latent_scale; see _sync_x0_clip
        pred_x0_latents = torch.nan_to_num(pred_x0_latents, nan=0.0, posinf=_clip, neginf=-_clip)
        pred_x0_latents = torch.clamp(pred_x0_latents, min=-_clip, max=_clip)
        
        with torch.amp.autocast(device_type='cuda', enabled=False):
            pred_sr = self.decode_latent_to_sr(pred_x0_latents.float(), lr_eeg.float())
        pred_sr = torch.nan_to_num(pred_sr, nan=0.0, posinf=1e3, neginf=-1e3)
        
        # FIX #4: Generate intermediate predictions at different timesteps
        intermediate_srs = []
        T_max = self.scheduler.num_train_timesteps
        for k in range(1, n_intermediate + 1):
            # Sample intermediate timesteps spread across the schedule
            frac = k / (n_intermediate + 1)
            t_inter = torch.clamp(
                (timesteps.float() * frac).long(), min=0, max=T_max - 1
            )
            
            # Add noise at intermediate level
            noisy_inter = self.scheduler.add_noise(sr_latents, noise, t_inter)
            
            # Re-condition at intermediate timestep
            cond_inter, cond_pooled_inter = self.stc(
                x=lr_eeg, chan_pos=chan_pos, t_steps=t_inter,
                bad_mask=stc_bad_mask
            )
            
            # Predict noise at intermediate step
            pred_noise_inter = self.mtd(
                zt=noisy_inter, t_steps=t_inter,
                cond_tokens=cond_inter, cond_pooled=cond_pooled_inter
            )
            
            # Decode intermediate x0 prediction
            alpha_bar_inter = alphas_cumprod[t_inter].view(B, 1, 1)
            alpha_bar_inter = torch.clamp(alpha_bar_inter, min=1e-4, max=1.0)
            
            pred_x0_inter = (
                noisy_inter - torch.sqrt(1.0 - alpha_bar_inter) * pred_noise_inter
            ) / (torch.sqrt(alpha_bar_inter) + 1e-8)
            pred_x0_inter = torch.nan_to_num(pred_x0_inter, nan=0.0, posinf=_clip, neginf=-_clip)
            pred_x0_inter = torch.clamp(pred_x0_inter, min=-_clip, max=_clip)
            
            with torch.amp.autocast(device_type='cuda', enabled=False):
                sr_inter = self.decode_latent_to_sr(pred_x0_inter.float(), lr_eeg.float())
            sr_inter = torch.nan_to_num(sr_inter, nan=0.0, posinf=1e3, neginf=-1e3)
            
            # FIX #4 (weighting): weight by ABSOLUTE noise level, not by
            # position relative to the sampled t.  x0 is recovered by
            # dividing by sqrt(alpha_bar_t), which is ~0.0016 at t=999, so a
            # high-noise estimate is dominated by amplified prediction error.
            # `1 - frac` is relative, so at t=900 an intermediate at t=300
            # could still receive weight 0.67 despite being unreliable.
            t_norm = t_inter.float().mean() / max(T_max - 1, 1)
            weight = float((1.0 - t_norm).clamp(min=0.0) ** 2)
            intermediate_srs.append((sr_inter, weight))
        
        return loss, pred_sr, intermediate_srs

    @torch.no_grad()
    def sample_sr(self, lr_eeg, num_inference_steps=50, bad_channel_mask=None,
                  eta=0.0, ddim=True):
        """
        Generate SR from LR using full DDPM/DDIM sampling.
        
        Args:
            lr_eeg: (B, 16, T)
            num_inference_steps: Number of denoising steps
        Returns:
            sr_eeg: (B, 62, T)
        """
        B = lr_eeg.shape[0]
        
        # FIX #2: Apply bad-channel mask during inference
        # FIX #2 (consistency): all paths must use the SAME mechanism.
        # Zeroing encodes "missing" as the post-normalisation mean, which is
        # indistinguishable from a quiet channel.  The STC substitutes a
        # learned missing_token instead.  forward() already did this; this
        # path did not, so training and generation disagreed about what a bad
        # channel looks like.
        stc_bad_mask = (
            bad_channel_mask.float().to(lr_eeg.device)
            if bad_channel_mask is not None else None
        )
        
        # Get conditioning
        chan_pos = self.lr_positions.unsqueeze(0).expand(B, -1, -1).to(self.device)
        # FIX #5 (CRITICAL): conditioning must be recomputed at every reverse
        # step.  Training samples a random t and feeds it to the STC, so the
        # conditioning is a function of t -- and with FIX #3 the spatial gate
        # depends on t explicitly.  Computing it once at t=0 and reusing it
        # for all 50 steps pins the gate at its t=0 value during generation,
        # which is a different distribution from the one trained on and
        # silently cancels FIX #3.
        latents = torch.randn(B, self.num_patches, self.latent_dim, device=self.device)

        self.scheduler.set_timesteps(num_inference_steps)
        for t in self.scheduler.timesteps:
            t_batch = t.repeat(B).to(self.device).long()

            cond_tokens, cond_pooled = self.stc(
                lr_eeg, chan_pos, t_batch, bad_mask=stc_bad_mask
            )

            pred_noise = self.mtd(
                zt=latents,
                t_steps=t_batch,
                cond_tokens=cond_tokens,
                cond_pooled=cond_pooled
            )

            latents = self.scheduler.step(pred_noise, t, latents,
                                          eta=eta, ddim=ddim)

        # Decode clean latents to SR
        sr_eeg = self.decode_latent_to_sr(latents, lr_eeg)
        
        return sr_eeg

    @torch.no_grad()
    def sample_sr_multi(self, lr_eeg, num_inference_steps=50, n_samples=4,
                        bad_channel_mask=None, base=None):
        """Full multi-step DDIM, averaged over n_samples independent chains.

        Each chain is the paper's reverse process (50 DDIM steps from noise).
        Averaging chains started from different noise estimates the posterior
        MEAN, which is the minimum-error estimate; a single chain is one
        random draw from the posterior and pays its variance in PCC and NMSE.
        """
        acc = None
        for _ in range(n_samples):
            sr = self.sample_sr(lr_eeg, num_inference_steps=num_inference_steps,
                                bad_channel_mask=bad_channel_mask, eta=0.0, ddim=True)
            acc = sr if acc is None else acc + sr
        out = acc / n_samples
        return out if base is None else out + base

    @torch.no_grad()
    def sample_sr_oneshot(self, lr_eeg, t_start=900, n_samples=8,
                          bad_channel_mask=None, base=None):
        """Single-step generative SR: the inference procedure that MATCHES
        how this model is trained.

        forward() computes pred_x0 in ONE algebraic step at a random t and
        applies the MSE/MFE losses to that decode.  The iterative chain is
        never in the training objective, and empirically loses to this:
        on SEED-IV test (subjects 7/10/15), one-shot scores PCC 0.7181 vs
        0.5294 for 50-step DDIM and 0.2023 for the ancestral chain.

        t_start=900 rather than 999 because the cosine schedule has zero
        terminal SNR -- at t=999, sqrt(alpha_bar) ~ 0 and dividing by it makes
        x0_hat pure amplified noise.  Averaging n_samples independent draws
        averages down estimator variance; gains saturate by n_samples=8.

        t_start and n_samples were selected on the VALIDATION subjects and
        then held fixed for the test report.

        Args:
            lr_eeg: (B, 16, T)
            t_start: diffusion timestep to predict x0 from
            n_samples: independent noise draws to average
        Returns:
            sr_eeg: (B, 62, T)
        """
        B = lr_eeg.shape[0]
        stc_bad_mask = (
            bad_channel_mask.float().to(lr_eeg.device)
            if bad_channel_mask is not None else None
        )
        chan_pos = self.lr_positions.unsqueeze(0).expand(B, -1, -1).to(self.device)
        t_batch = torch.full((B,), t_start, device=self.device, dtype=torch.long)

        alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)
        alpha_bar_t = alphas_cumprod[t_batch].view(B, 1, 1).clamp(min=1e-8)
        _clip = self._x0_clip()   # follows latent_scale; see _sync_x0_clip

        # Conditioning depends only on (lr_eeg, t), so compute it once.
        cond_tokens, cond_pooled = self.stc(
            lr_eeg, chan_pos, t_batch, bad_mask=stc_bad_mask
        )

        acc = None
        for _ in range(n_samples):
            zt = torch.randn(B, self.num_patches, self.latent_dim,
                             device=self.device)
            pred_noise = self.mtd(zt=zt, t_steps=t_batch,
                                  cond_tokens=cond_tokens,
                                  cond_pooled=cond_pooled)
            x0 = (zt - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()
            x0 = torch.nan_to_num(x0).clamp(-_clip, _clip)
            sr = self.decode_latent_to_sr(x0.float(), lr_eeg.float())
            acc = sr if acc is None else acc + sr
        out = acc / n_samples
        return out if base is None else out + base
