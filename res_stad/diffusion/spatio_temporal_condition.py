"""
Spatio-Temporal Condition Module with Graph Harmonic Innovation
Based on STAD paper Section III.C.2 + Your graph-based embedding innovation

This module extracts spatio-temporal features from LR EEG to guide the diffusion process.
YOUR INNOVATION: Using graph harmonic (Laplacian eigenvectors) for spatial embeddings
instead of simple position embeddings.
"""
import torch
import torch.nn as nn
import numpy as np
from sklearn.neighbors import kneighbors_graph
from scipy.sparse import csgraph

# -------------------------------------------------------------
# Diffusion timestep embedding
# -------------------------------------------------------------
def sinusoidal_embedding(timesteps, dim):
    """Sinusoidal positional encoding for diffusion timesteps"""
    half = dim // 2
    freqs = torch.exp(
        -np.log(10000) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return emb

# -------------------------------------------------------------
# Graph Harmonic Spatial Embeddings (YOUR INNOVATION)
# -------------------------------------------------------------
def compute_graph_harmonics(chan_pos, k=8, n_neighbors=4):
    """
    Compute graph Laplacian eigenvectors for spatial embeddings.
    
    YOUR INNOVATION: Instead of standard spatial position embeddings,
    use spectral graph theory to capture topological structure of electrode layout.
    
    Args:
        chan_pos: (C, 2) or (B, C, 2) - channel positions
        k: number of eigenvectors (harmonics) to use
        n_neighbors: number of neighbors for graph construction
    
    Returns:
        basis: (C, k) - graph harmonic basis functions
    """
    if isinstance(chan_pos, torch.Tensor):
        chan_pos = chan_pos.detach().cpu().numpy()
    
    # Handle batch dimension
    if chan_pos.ndim == 3:
        chan_pos = chan_pos[0]  # Use first sample (positions are same across batch)
    
    C = chan_pos.shape[0]
    
    # Build k-NN graph from electrode positions
    A = kneighbors_graph(
        chan_pos, 
        n_neighbors=min(n_neighbors, C-1), 
        mode='connectivity', 
        include_self=False
    ).toarray()
    
    # Compute normalized graph Laplacian
    # L = D^(-1/2) * (D - A) * D^(-1/2)
    L = csgraph.laplacian(A, normed=True)
    
    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    
    # Take first k+1 eigenvectors (skip the constant first one)
    # These are the "harmonic" basis functions on the electrode graph
    k_req = k
    if k + 1 > C:
        k = C - 1
    basis = eigenvectors[:, 1:k+1]  # (C, k)
    # With few electrodes (e.g. 8 observed on DEAP) only C-1 non-constant
    # harmonics exist; zero-pad so harmonic_proj still receives k_req columns.
    if basis.shape[1] < k_req:
        basis = np.pad(basis, ((0, 0), (0, k_req - basis.shape[1])))

    return torch.tensor(basis, dtype=torch.float32)

# -------------------------------------------------------------
def _cosine_alphas_cumprod(timesteps, s=0.008):
    """Cosine schedule, matching DDPMScheduler._cosine_beta_schedule.

    Lets the spatial gate derive alpha_bar without threading the scheduler
    through every constructor.  Pass alphas_cumprod explicitly if you change
    the beta schedule, or the gate and the diffusion process will disagree.
    """
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    ac = torch.cos((steps + s) / (1 + s) * np.pi / 2) ** 2
    ac = ac / ac[0]
    betas = torch.clip(1 - ac[1:] / ac[:-1], 1e-4, 0.9999).float()
    return torch.cumprod(1.0 - betas, dim=0)


# -------------------------------------------------------------
# Step-Aware Spatial Gate (FIX #3)
# -------------------------------------------------------------
class TimestepSpatialGate(nn.Module):
    """
    FIX #3: Step-Aware Dynamic Spatial Graph -- S(t) = alpha_t * S.

    At t=1000 the latent is numerically pure noise, so there is no brain
    geometry to locate; at t=0 the structural prior should apply in full.

    mode='alpha_bar' (default) takes alpha_t = sqrt(alpha_bar_t) directly from
    the diffusion schedule.  That quantity IS the coefficient on the clean
    latent in the forward process, so it is exactly "how much signal remains".
    It is parameter-free and monotonic by construction:

        t     0        250      500      750      999
        gate  0.99995  0.91954  0.70150  0.37832  0.00002

    mode='learned' keeps the original sigmoid MLP.  It is retained for
    ablation but is NOT the default: nothing in the training objective
    supervises it toward the intended shape, and in testing it converged flat
    at ~0.46 for every timestep -- i.e. it learned to ignore t entirely, which
    makes a null result uninformative rather than evidence against the idea.
    """
    def __init__(self, embed_dim, mode='alpha_bar', alphas_cumprod=None,
                 num_train_timesteps=1000):
        super().__init__()
        if mode not in ('alpha_bar', 'linear', 'learned'):
            raise ValueError(f"mode must be 'alpha_bar', 'linear' or 'learned', got {mode!r}")
        self.mode = mode
        self.num_train_timesteps = num_train_timesteps

        if mode == 'alpha_bar':
            if alphas_cumprod is None:
                # Rebuild the same cosine schedule DDPMScheduler uses, so this
                # module stays usable without threading the scheduler through
                # every constructor.  Pass alphas_cumprod explicitly if you
                # change the beta schedule.
                alphas_cumprod = _cosine_alphas_cumprod(num_train_timesteps)
            self.register_buffer('alphas_cumprod', alphas_cumprod.detach().clone())
        elif mode == 'learned':
            self.gate_mlp = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 4),
                nn.SiLU(),
                nn.Linear(embed_dim // 4, 1),
                nn.Sigmoid()
            )

    def forward(self, t_embedding, t_steps=None):
        """
        Args:
            t_embedding: (B, embed_dim) - timestep embedding
            t_steps:     (B,) integer timesteps; required for the
                         schedule-derived modes.
        Returns:
            alpha_t: (B, 1, 1, 1) - gate scalar for spatial features
        """
        if self.mode == 'learned':
            alpha_t = self.gate_mlp(t_embedding)
        else:
            if t_steps is None:
                raise ValueError(f"mode={self.mode!r} requires t_steps")
            if self.mode == 'alpha_bar':
                ab = self.alphas_cumprod.to(t_steps.device)[t_steps]
                alpha_t = ab.sqrt().clamp(0.0, 1.0)[:, None]
            else:  # linear
                ramp = 1.0 - t_steps.float() / max(self.num_train_timesteps - 1, 1)
                alpha_t = ramp.clamp(0.0, 1.0)[:, None]
        return alpha_t.unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1, 1)

# -------------------------------------------------------------
# 1D Convolution Block for Temporal Feature Extraction
# -------------------------------------------------------------
class TemporalConvBlock(nn.Module):
    """1D convolution for temporal feature extraction (STAD paper)"""
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Args:
            x: (B, C, T)
        Returns:
            (B, C, T)
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

# -------------------------------------------------------------
# Spatio-Temporal Condition Module (YOUR VERSION WITH INNOVATION)
# -------------------------------------------------------------
class SpatioTemporalConditionModule(nn.Module):
    """
    Extracts spatio-temporal features from LR EEG to condition the diffusion process.
    
    Based on STAD paper Section III.C.2:
    - Temporal processing: 1D CNN + Transformer
    - Spatial processing: YOUR INNOVATION - Graph harmonic embeddings
    - Output: Conditioning tokens for cross-attention in diffusion model
    """
    def __init__(
        self,
        n_channels=64,        # LR EEG channels
        seq_len=350,          # Temporal length (350ms as per paper)
        embed_dim=256,        # Model dimension
        n_harmonics=8,        # Number of graph harmonics (YOUR PARAMETER)
        patch_size=16,        # Temporal patch size
        n_transformer_layers=4,
        n_heads=8,
        dropout=0.1,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.n_harmonics = n_harmonics
        self.patch_size = patch_size
        self.n_patches = seq_len // patch_size
        
        # === YOUR INNOVATION: Graph Harmonic Spatial Embeddings ===
        self.register_buffer("graph_harmonics", None)  # Will be computed on first forward
        self.harmonic_proj = nn.Linear(n_harmonics, embed_dim)
        
        # === Temporal Processing (STAD paper) ===
        # 1D CNN for initial temporal feature extraction
        self.temporal_conv = TemporalConvBlock(n_channels, embed_dim, kernel_size=5)
        
        # Patch embedding for temporal patches
        self.patch_embed = nn.Linear(patch_size, embed_dim)
        
        # Positional encoding for temporal patches
        self.pos_embed = nn.Parameter(
            torch.randn(1, n_channels, self.n_patches, embed_dim) * 0.02
        )
        
        # === Transformer for Spatio-Temporal Integration ===
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=4 * embed_dim,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_transformer_layers)
        
        # === Timestep Embedding (Diffusion conditioning) ===
        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.SiLU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )
        
        # FIX #3: Step-Aware Spatial Gate
        self.spatial_gate = TimestepSpatialGate(embed_dim)

        # FIX #2: a learned token marking "this electrode was not observed".
        # Zeroing the channel instead is ambiguous: after normalisation zero
        # IS the mean, so a zeroed channel is indistinguishable from one
        # sitting at baseline, and the model cannot tell missing from quiet.
        self.missing_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
        
        self.norm = nn.LayerNorm(embed_dim)
    
    def _compute_harmonics_if_needed(self, chan_pos):
        """Compute graph harmonics on first forward pass"""
        if self.graph_harmonics is None:
            harmonics = compute_graph_harmonics(
                chan_pos, 
                k=self.n_harmonics,
                n_neighbors=4
            ).to(chan_pos.device)
            self.graph_harmonics = harmonics
        return self.graph_harmonics
    
    def forward(self, x, chan_pos, t_steps, bad_mask=None):
        B, C, T = x.shape
        n_patches = T // self.patch_size
        usable_len = n_patches * self.patch_size

        if n_patches != self.n_patches:
            raise ValueError(
                f"Expected {self.n_patches} temporal patches from seq_len={self.seq_len}, "
                f"but got {n_patches} patches from input length T={T}."
            )
        if usable_len != T:
            # Keep full patches only; avoids shape drift when T is not divisible by patch_size.
            x = x[:, :, :usable_len]
        
        # 1) Patch-wise temporal embedding (paper-aligned tokenization by channel and patch)
        x_patches = x.reshape(B, C, n_patches, self.patch_size)  # (B, C, N, patch_size)
        temporal_tokens = self.patch_embed(x_patches)  # (B, C, N, embed_dim)

        # 2) Temporal convolution context (local temporal patterns), projected to patch tokens
        x_conv = self.temporal_conv(x)  # (B, embed_dim, T)
        x_conv = x_conv.reshape(B, self.embed_dim, n_patches, self.patch_size).mean(dim=-1)
        x_conv = x_conv.permute(0, 2, 1).unsqueeze(1).expand(-1, C, -1, -1)  # (B, C, N, embed_dim)

        temporal_feat = temporal_tokens + x_conv + self.pos_embed
        
        # 3. Spatial with step-aware gate (FIX #3)
        harmonics = self._compute_harmonics_if_needed(chan_pos)
        spatial_feat = self.harmonic_proj(harmonics).unsqueeze(0).unsqueeze(2).expand(B, -1, n_patches, -1)
        
        # 4. Time embedding
        t_sinusoidal = sinusoidal_embedding(t_steps, self.embed_dim)
        t_emb = self.time_mlp(t_sinusoidal).unsqueeze(1).unsqueeze(2).expand(-1, C, n_patches, -1)
        
        # FIX #3: Apply step-aware gate to spatial features.
        # At t=1000 (pure noise), alpha_t → 0, suppressing spatial guidance.
        # At t=0 (clean signal), alpha_t → 1, enabling full spatial guidance.
        alpha_t = self.spatial_gate(t_sinusoidal, t_steps)  # (B, 1, 1, 1)
        spatial_feat = alpha_t * spatial_feat
        
        # 5. Fusion + Transformer
        fused_feat = temporal_feat + spatial_feat + t_emb

        # FIX #2: replace unobserved electrodes with the learned token.
        if bad_mask is not None:
            keep = (1.0 - bad_mask.to(fused_feat.dtype))[:, :, None, None]
            fused_feat = fused_feat * keep + self.missing_token * (1.0 - keep)

        fused_flat = fused_feat.reshape(B, C * n_patches, self.embed_dim)
        cond_flat = self.transformer(fused_flat)
        # STAGE 1 FIX (Finding A): Retain all time-patch tokens (C * n_patches)
        # instead of averaging the time axis away with mean(dim=2).
        # This allows cross-attention in MTD to directly attend to time-localised tokens.
        cond_norm = self.norm(cond_flat)
        cond_tokens = cond_norm  # (B, C * n_patches, embed_dim)
        cond_pooled = cond_norm.mean(dim=1)  # (B, embed_dim)
        
        return cond_tokens, cond_pooled



# -------------------------------------------------------------
# Lightweight version for faster training (optional)
# -------------------------------------------------------------
class LightweightSpatioTemporalConditionModule(nn.Module):
    """
    Simplified version with fewer parameters for faster experimentation.
    Still maintains graph harmonic innovation.
    """
    def __init__(
        self,
        n_channels=64,
        seq_len=350,
        embed_dim=128,
        n_harmonics=8,
        n_transformer_layers=2,  # Reduced from 4
        n_heads=4,               # Reduced from 8
    ):
        super().__init__()
        self.n_channels = n_channels
        self.embed_dim = embed_dim
        self.n_harmonics = n_harmonics
        
        # Graph harmonics
        self.register_buffer("graph_harmonics", None)
        self.harmonic_proj = nn.Linear(n_harmonics, embed_dim)
        
        # Simple temporal CNN
        self.temporal_cnn = nn.Sequential(
            nn.Conv1d(n_channels, embed_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
        )
        
        # Simplified transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=2 * embed_dim,  # Reduced
            dropout=0.1,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_transformer_layers)
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Linear(embed_dim * 2, embed_dim)
        )
        
        # FIX #3: Step-Aware Spatial Gate
        self.spatial_gate = TimestepSpatialGate(embed_dim)
    
    def forward(self, x, chan_pos, t_steps):
        """Simplified forward pass"""
        B, C, T = x.shape
        
        # Temporal features
        temporal_feat = self.temporal_cnn(x)  # (B, embed_dim, T)
        temporal_feat = temporal_feat.mean(dim=2)  # (B, embed_dim)
        temporal_feat = temporal_feat.unsqueeze(1).expand(-1, C, -1)  # (B, C, embed_dim)
        
        # Spatial features (graph harmonics)
        if self.graph_harmonics is None:
            harmonics = compute_graph_harmonics(chan_pos, k=self.n_harmonics)
            self.graph_harmonics = harmonics.to(x.device)
        
        spatial_feat = self.harmonic_proj(self.graph_harmonics)  # (C, embed_dim)
        spatial_feat = spatial_feat.unsqueeze(0).expand(B, -1, -1)  # (B, C, embed_dim)
        
        # Time embedding
        t_emb = sinusoidal_embedding(t_steps, self.embed_dim)
        t_emb = self.time_mlp(t_emb).unsqueeze(1).expand(-1, C, -1)  # (B, C, embed_dim)
        
        # FIX #3: Apply step-aware gate to spatial features
        alpha_t = self.spatial_gate(sinusoidal_embedding(t_steps, self.embed_dim), t_steps)  # (B, 1, 1, 1)
        spatial_feat = alpha_t.squeeze(-1) * spatial_feat  # (B, C, embed_dim)
        
        # Fusion
        fused = temporal_feat + spatial_feat + t_emb
        
        # Transformer
        cond_tokens = self.transformer(fused)
        cond_pooled = cond_tokens.mean(dim=1)
        
        return cond_tokens, cond_pooled
