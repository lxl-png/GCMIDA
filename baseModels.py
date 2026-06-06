import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module


class GNNLayer(Module):
    def __init__(self, in_features_dim, out_features_dim, activation='relu', use_bias=True):
        super(GNNLayer, self).__init__()
        self.in_features = in_features_dim
        self.out_features = out_features_dim
        self.use_bias = use_bias
        self.weight = Parameter(torch.FloatTensor(in_features_dim, out_features_dim))
        if self.use_bias:
            self.bias = Parameter(torch.FloatTensor(out_features_dim))
        self.init_parameters()

        self._bn1d = nn.BatchNorm1d(out_features_dim)
        if activation == 'sigmoid':
            self._activation = nn.Sigmoid()
        elif activation == 'leakyrelu':
            self._activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'tanh':
            self._activation = nn.Tanh()
        elif activation == 'relu':
            self._activation = nn.ReLU()
        else:
            raise ValueError(f'Unknown activation type {activation}')

    def init_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)
        if self.use_bias:
            torch.nn.init.zeros_(self.bias)
        else:
            self.register_parameter('bias', None)

    def forward(self, features, adj, active=True, batchnorm=True):
        support = torch.mm(features, self.weight)
        output = torch.spmm(adj, support)
        if self.use_bias:
            output += self.bias
        if batchnorm:
            output = self._bn1d(output)
        if active:
            output = self._activation(output)
        return output


class GraphEncoder(nn.Module):
    def __init__(self, encoder_dim, activation='relu', batchnorm=True):
        super(GraphEncoder, self).__init__()
        self._dim = len(encoder_dim) - 1
        self._activation = activation
        self._batchnorm = batchnorm

        encoder_layers = []
        for i in range(self._dim):
            encoder_layers.append(GNNLayer(encoder_dim[i], encoder_dim[i + 1], activation=self._activation))
        self._encoder = nn.Sequential(*encoder_layers)

    def forward(self, x, adj, skip_connect=True):
        z = self._encoder[0](x, adj)
        for layer in self._encoder[1:-1]:
            z_new = layer(z, adj)
            z = z_new + z if skip_connect and z_new.shape == z.shape else z_new
        z = self._encoder[-1](z, adj, active=False, batchnorm=False)
        return z


class MultiHeadAttentionLayer(nn.Module):
    """Indicator-aware multi-head attention over two view tokens.

    mask: [N, 2], 1 means the view exists and 0 means the view is missing.
    Missing views are excluded from attention keys and from final token pooling.
    """
    def __init__(self, in_dim, num_heads=4):
        super(MultiHeadAttentionLayer, self).__init__()
        self.num_heads = num_heads
        self.query = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(num_heads)])
        self.key = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(num_heads)])
        self.value = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(num_heads)])
        self.fc_out = nn.Linear(num_heads * in_dim, in_dim)

    def forward(self, z1, z2, mask=None):
        z = torch.stack([z1, z2], dim=1)  # [N, 2, D]

        if mask is None:
            valid = torch.ones(z.size(0), z.size(1), dtype=torch.bool, device=z.device)
        else:
            valid = mask.to(device=z.device).bool()

        z = z * valid.unsqueeze(-1).float()

        head_outs = []
        for h in range(self.num_heads):
            Q = self.query[h](z)
            K = self.key[h](z)
            V = self.value[h](z)

            scores = torch.matmul(Q, K.transpose(-1, -2)) / (Q.size(-1) ** 0.5)  # [N, 2, 2]

            # Do not attend to missing key/value tokens.
            scores = scores.masked_fill(~valid.unsqueeze(1), -1e9)
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, V)  # [N, 2, D]

            # Aggregate only available query tokens.
            out = out * valid.unsqueeze(-1).float()
            denom = valid.sum(dim=1, keepdim=True).clamp_min(1).float()
            head_out = out.sum(dim=1) / denom
            head_outs.append(head_out)

        multihead_out = torch.cat(head_outs, dim=-1)
        return self.fc_out(multihead_out)


class MLP(nn.Module):
    """Two-layer projection head."""
    def __init__(self, in_dim, out_dim):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)
