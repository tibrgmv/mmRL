import torch, torch.nn as nn

class Inception1D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.b1 = nn.Conv1d(in_ch, out_ch, 1)
        self.b3 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.b5 = nn.Conv1d(in_ch, out_ch, 5, padding=2)
        self.pool = nn.Conv1d(in_ch, out_ch, 1)
        self.mp = nn.MaxPool1d(3, stride=1, padding=1)
    def forward(self, x):
        return torch.cat([self.b1(x), self.b3(x), self.b5(x), self.pool(self.mp(x))], dim=1)

class AttnLOB(nn.Module):
    def __init__(self, in_T, in_feat, hid, attn_heads, attn_dim, dropout, concat_dynamic=True, dyn_dim=0):
        super().__init__()
        self.concat_dynamic=concat_dynamic

        conv1 = nn.Conv2d(1, 32, (1,2), stride=(1,2))
        conv2 = nn.Conv2d(32, 32, (1,5), stride=(1,5))
        conv3 = nn.Conv2d(32, 32, (1,4))

        self.conv = nn.Sequential(
            conv1, 
            nn.ReLU(), 
            conv2, 
            nn.ReLU(), 
            conv3, 
            nn.ReLU()
        )

        c_out = ((in_feat//2)//5 - 3 + 1)

        ch = 32
        self.merge = nn.Conv2d(ch, 64, (1,1))
        self.flat = nn.Flatten(2,3)
        self.incept = Inception1D(64, hid)

        attn_layer = nn.TransformerEncoderLayer(
            d_model=hid*4, 
            nhead=attn_heads, 
            dim_feedforward=attn_dim, 
            dropout=dropout, 
            batch_first=True
        )
        self.enc = nn.TransformerEncoder(attn_layer, num_layers=1)
        final_in = hid*4 + (dyn_dim if concat_dynamic else 0) + 2

        self.head_policy = nn.Sequential(
            nn.Linear(final_in, hid), 
            nn.ReLU(), 
            nn.Linear(hid, 2), 
            nn.Tanh()
        )
        
        self.head_value = nn.Sequential(
            nn.Linear(final_in, hid), 
            nn.ReLU(), 
            nn.Linear(hid, 1)
        )
        
    def forward(self, lob_seq, agent_state=None, dyn=None):
        b,t,f = lob_seq.shape
        x = lob_seq.unsqueeze(1).transpose(2,3)
        x = self.conv(x)
        x = self.merge(x)
        x = self.flat(x).transpose(1,2)
        x = self.incept(x.transpose(1,2)).transpose(1,2)
        x = self.enc(x)
        x = x[:,-1,:]
        if agent_state is None: agent_state = torch.zeros(b,2, device=x.device)
        feats = [x, agent_state]
        if self.concat_dynamic and dyn is not None: feats.append(dyn)
        z = torch.cat(feats, dim=1)
        pi = self.head_policy(z)
        v = self.head_value(z).squeeze(-1)
        return pi, v
