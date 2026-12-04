"""App models with four extra ipsilateral coordinates at the input layer only."""
import torch
from torch import nn
from torch.nn import functional as F

from cnn import GdiCNN, SameConv
from bilateral import BilateralSTT
from model.Transformer import SpatioTemporalTransformer


class ArmCNN(GdiCNN):
    def __init__(self):
        super().__init__()
        original = self.convs[0]
        wide = SameConv(16, 32, 8)
        with torch.no_grad():
            wide.weight.zero_()
            wide.weight[:, :12].copy_(original.weight)
            wide.bias.copy_(original.bias)
        self.convs[0] = wide

    def forward(self, x):
        x = x.reshape(-1,124,16).transpose(1,2).contiguous()
        for i, (conv, norm) in enumerate(zip(self.convs,self.norms)):
            x = norm(F.relu(conv(x)))
            if i % 2:
                x = self.dropout(F.max_pool1d(x,3 if i == 5 else 2))
        return self.output(F.relu(self.hidden(x.transpose(1,2).reshape(len(x),-1))))[:,0]


def widen_embedding(stt):
    original = stt.joint_embedding
    wide = nn.Linear(6,12)
    with torch.no_grad():
        wide.weight.zero_()
        wide.weight[:,:2].copy_(original.weight)
        wide.bias.copy_(original.bias)
    stt.joint_embedding = wide


def tokens(x):
    lower = x[..., :8].reshape(-1,124,4,2)
    arms = x[..., 12:].reshape(-1,124,1,4).expand(-1,-1,4,-1)
    return torch.cat([lower, arms],-1)


class ArmSTT(SpatioTemporalTransformer):
    def __init__(self):
        super().__init__(num_frame=124,num_joints=4,in_chans=2,joint_embed_dim=12,num_heads=2,drop_rate=0.)
        widen_embedding(self)

    def forward(self,x):
        return super().forward(tokens(x))


class ArmBilateral(BilateralSTT):
    def __init__(self):
        super().__init__()
        widen_embedding(self.encoder)

    def forward(self,x):
        t = tokens(x).reshape(-1,2,124,4,6)
        z = self.encoder(t.flatten(0,1)).reshape(-1,2,48)
        avg = (z[:,0] + z[:,1]) * .5
        diff = (z[:,0] - z[:,1]) * .5
        identical = (t[:,0] == t[:,1]).flatten(1).all(1)
        diff = torch.where(identical[:,None],torch.zeros_like(diff),diff)
        common = self.common(torch.cat([avg,diff.abs()],-1))
        delta = (self.difference(torch.cat([avg,diff],-1)) -
                 self.difference(torch.cat([avg,-diff],-1))) * .5
        return torch.cat([common+delta,common-delta],-1).reshape(-1)


MODELS = {'CNN':ArmCNN, 'STT':ArmSTT, 'bilateral':ArmBilateral}


def stock_replay(extended,family,x):
    if family == 'CNN':
        stock = GdiCNN()
    elif family == 'STT':
        stock = SpatioTemporalTransformer(num_frame=124,num_joints=4,in_chans=2,joint_embed_dim=12,num_heads=2)
    else:
        stock = BilateralSTT()
    state = extended.state_dict().copy()
    key = {'CNN':'convs.0.weight','STT':'joint_embedding.weight',
           'bilateral':'encoder.joint_embedding.weight'}[family]
    state[key] = state[key][:,:12 if family=='CNN' else 2]
    stock.load_state_dict(state,strict=True)
    stock.to(x.device).eval()
    if family == 'CNN':
        return stock(x[...,:12].reshape(-1,124,12).transpose(1,2).contiguous())[:,0]
    coords = x[...,:8].reshape(-1,2,124,4,2)
    return stock(coords if family=='bilateral' else coords.flatten(0,1))
