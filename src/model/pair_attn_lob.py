"""
Model for processing two LOBs (cointegrated pair of assets)
"""
import torch
import torch.nn as nn
from model.attn_lob import Inception1D

class PairAttnLOB(nn.Module):
    def __init__(self, in_T, in_feat, hid, attn_heads, attn_dim, dropout, 
                 concat_dynamic=True, dyn_dim=0, spread_feat_dim=2):
        """
        Args:
            in_T: temporal window length
            in_feat: feature dimension of one LOB (usually 2*levels + 2*levels = 4*levels)
            hid: hidden layer dimension
            attn_heads: number of attention heads
            attn_dim: feedforward layer dimension
            dropout: dropout
            concat_dynamic: whether to use dynamic features
            dyn_dim: dynamic features dimension (for each asset)
            spread_feat_dim: spread features dimension (e.g., spread, spread_pct)
        """
        super().__init__()
        self.concat_dynamic = concat_dynamic
        
        # Convolutional layers for LOB processing (same for both assets)
        conv1 = nn.Conv2d(1, 32, (1, 2), stride=(1, 2))
        conv2 = nn.Conv2d(32, 32, (1, 5), stride=(1, 5))
        conv3 = nn.Conv2d(32, 32, (1, 4))
        
        self.conv = nn.Sequential(
            conv1,
            nn.ReLU(),
            conv2,
            nn.ReLU(),
            conv3,
            nn.ReLU()
        )
        
        c_out = ((in_feat // 2) // 5 - 3 + 1)
        
        ch = 32
        self.merge = nn.Conv2d(ch, 64, (1, 1))
        self.flat = nn.Flatten(2, 3)
        self.incept = Inception1D(64, hid)
        
        # Transformer encoder for temporal sequences
        attn_layer = nn.TransformerEncoderLayer(
            d_model=hid * 4,
            nhead=attn_heads,
            dim_feedforward=attn_dim,
            dropout=dropout,
            batch_first=True
        )
        self.enc = nn.TransformerEncoder(attn_layer, num_layers=1)
        
        # Cross-asset attention for connection between two assets
        cross_attn_layer = nn.TransformerEncoderLayer(
            d_model=hid * 4,
            nhead=attn_heads,
            dim_feedforward=attn_dim,
            dropout=dropout,
            batch_first=True
        )
        self.cross_enc = nn.TransformerEncoder(cross_attn_layer, num_layers=1)
        
        # Final features dimension:
        # - LOB features for asset 1: hid*4
        # - LOB features for asset 2: hid*4
        # - Spread features: spread_feat_dim
        # - Agent state: 4 (inv1, inv2, time_left, spread_current)
        # - Dynamic features: dyn_dim * 2 (for both assets)
        final_in = (hid * 4 * 2 +  # both LOBs
                   spread_feat_dim +  # spread features
                   4 +  # agent state (inv1, inv2, time_left, spread)
                   (dyn_dim * 2 if concat_dynamic else 0))  # dynamic features
        
        self.head_policy = nn.Sequential(
            nn.Linear(final_in, hid * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid * 2, hid),
            nn.ReLU(),
            nn.Linear(hid, 4),  # 4 actions: bias1, spread1, bias2, spread2
            nn.Tanh()
        )
        
        self.head_value = nn.Sequential(
            nn.Linear(final_in, hid * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid * 2, hid),
            nn.ReLU(),
            nn.Linear(hid, 1)
        )
    
    def forward(self, lob_seq1, lob_seq2, agent_state=None, dyn1=None, dyn2=None, spread_feat=None):
        """
        Forward pass for pair of assets
        
        Args:
            lob_seq1: [batch, T, features1] - LOB of first asset
            lob_seq2: [batch, T, features2] - LOB of second asset
            agent_state: [batch, 4] - (inv1, inv2, time_left, current_spread)
            dyn1: [batch, dyn_dim] - dynamic features of first asset
            dyn2: [batch, dyn_dim] - dynamic features of second asset
            spread_feat: [batch, spread_feat_dim] - spread features (spread, spread_pct, etc.)
        """
        b, t, f = lob_seq1.shape
        
        # Process first LOB
        x1 = lob_seq1.unsqueeze(1).transpose(2, 3)  # [b, 1, f, T]
        x1 = self.conv(x1)  # [b, 32, f', T']
        x1 = self.merge(x1)  # [b, 64, f', T']
        x1 = self.flat(x1).transpose(1, 2)  # [b, T', f'*64]
        x1 = self.incept(x1.transpose(1, 2)).transpose(1, 2)  # [b, T', hid*4]
        x1 = self.enc(x1)  # [b, T', hid*4]
        x1 = x1[:, -1, :]  # [b, hid*4] - take last temporal step
        
        # Process second LOB (same architecture)
        x2 = lob_seq2.unsqueeze(1).transpose(2, 3)
        x2 = self.conv(x2)
        x2 = self.merge(x2)
        x2 = self.flat(x2).transpose(1, 2)
        x2 = self.incept(x2.transpose(1, 2)).transpose(1, 2)
        x2 = self.enc(x2)
        x2 = x2[:, -1, :]  # [b, hid*4]
        
        # Cross-asset attention: combine features of both assets
        # Create sequence of two elements [asset1_features, asset2_features]
        cross_input = torch.stack([x1, x2], dim=1)  # [b, 2, hid*4]
        cross_output = self.cross_enc(cross_input)  # [b, 2, hid*4]
        x1_enhanced = cross_output[:, 0, :]  # [b, hid*4]
        x2_enhanced = cross_output[:, 1, :]  # [b, hid*4]
        
        # Combine all features
        feats = [x1_enhanced, x2_enhanced]
        
        # Add spread features
        if spread_feat is not None:
            feats.append(spread_feat)
        else:
            # If spread features not provided, use zeros
            feats.append(torch.zeros(b, 2, device=x1.device))
        
        # Add agent state
        if agent_state is None:
            agent_state = torch.zeros(b, 4, device=x1.device)
        feats.append(agent_state)
        
        # Add dynamic features
        if self.concat_dynamic:
            if dyn1 is not None and dyn2 is not None:
                feats.append(torch.cat([dyn1, dyn2], dim=1))
            elif dyn1 is not None:
                feats.append(torch.cat([dyn1, torch.zeros_like(dyn1)], dim=1))
            elif dyn2 is not None:
                feats.append(torch.cat([torch.zeros_like(dyn2), dyn2], dim=1))
            else:
                # If dynamic features not provided but needed, use zeros
                if hasattr(self, '_dyn_dim') and self._dyn_dim > 0:
                    feats.append(torch.zeros(b, self._dyn_dim * 2, device=x1.device))
        
        z = torch.cat(feats, dim=1)  # [b, final_in]
        
        pi = self.head_policy(z)  # [b, 4]
        v = self.head_value(z).squeeze(-1)  # [b]
        
        return pi, v


