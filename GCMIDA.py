import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baseModels import MultiHeadAttentionLayer, GraphEncoder, MLP
from utils.loss import MMD
from utils.loss import MMI_SimCLR as MMI
from utils.evaluation import evaluation
from utils.kmeans_gpu import kmeans

EPS = 1e-12


class GCMIDA(nn.Module):
    def __init__(self, config):
        super(GCMIDA, self).__init__()
        self._config = config
        self.latent_dim = config['latent_dim']
        self.n_clusters = config['n_clusters']
        self.ema_momentum = config['training'].get('ema_momentum', 0.9)

        self.gcnEncoder1 = GraphEncoder(
            [config['in_dims'][0]] + config['gcn_hidden_dims'] + [self.latent_dim]
        )
        self.gcnEncoder2 = GraphEncoder(
            [config['in_dims'][1]] + config['gcn_hidden_dims'] + [self.latent_dim]
        )

        self.instance_projector1 = MLP(self.latent_dim, self.latent_dim)
        self.instance_projector2 = MLP(self.latent_dim, self.latent_dim)

        self.decoder1 = nn.Linear(self.latent_dim, config['in_dims'][0])
        self.decoder2 = nn.Linear(self.latent_dim, config['in_dims'][1])

        self.att_layer = MultiHeadAttentionLayer(self.latent_dim)

        self.cluster_layer = nn.Parameter(torch.Tensor(self.n_clusters, self.latent_dim))
        torch.nn.init.xavier_uniform_(self.cluster_layer.data)

        self.register_buffer("p_ema", torch.zeros(config['n_clusters']))

    def attention_fusion(self, z1, z2, mask=None):
        if mask is not None:
            z1 = z1 * mask[:, 0].float().unsqueeze(1)
            z2 = z2 * mask[:, 1].float().unsqueeze(1)
        return self.att_layer(z1, z2, mask=mask)

    def forward(self, x1, x2, adj1, adj2, mask):
        h1 = self.gcnEncoder1(x1, adj1)
        h2 = self.gcnEncoder2(x2, adj2)

        z1 = F.normalize(self.instance_projector1(h1), dim=1)
        z2 = F.normalize(self.instance_projector2(h2), dim=1)

        z_fused = self.attention_fusion(z1, z2, mask)

        rec1 = self.decoder1(h1)
        rec2 = self.decoder2(h2)

        return h1, h2, z1, z2, z_fused, rec1, rec2

    def soft_assignment(self, z, alpha=1.0):
        dist = torch.sum((z.unsqueeze(1) - self.cluster_layer) ** 2, dim=2)
        q = (1.0 + dist / alpha) ** (-(alpha + 1.0) / 2.0)
        q = (q.t() / (q.sum(1) + EPS)).t()
        return q

    def target_distribution(self, q):
        weight = (q ** 2) / (q.sum(0) + EPS)
        p = (weight.t() / (weight.sum(1) + EPS)).t()
        return p.detach()

    @torch.no_grad()
    def update_cluster_center(self, p, z):
        soft_cluster = torch.matmul(p.t(), z) / (p.sum(0).unsqueeze(1) + EPS)
        self.cluster_layer.data = (
            self.ema_momentum * self.cluster_layer.data
            + (1 - self.ema_momentum) * soft_cluster.data
        )
        self.cluster_layer.data = F.normalize(self.cluster_layer.data, dim=1)

    @torch.no_grad()
    def update_target_ema(self, p):
        self.p_ema = (
            self.ema_momentum * self.p_ema
            + (1 - self.ema_momentum) * p.mean(dim=0).detach()
        )


@torch.no_grad()
def kmeans_init_cluster(model, x1, x2, adj1, adj2, mask, device, n_clusters):
    model.eval()
    _, _, _, _, z_init, _, _ = model(x1, x2, adj1, adj2, mask)
    labels, centers = kmeans(z_init.to(device), n_clusters, device=device)
    model.cluster_layer.data = centers.to(torch.float32).to(device)
    print("GPU KMeans initialization finished.")
    return labels


def _observed_mse(rec, target, obs):
    if obs.sum().item() == 0:
        return rec.new_tensor(0.0)
    return F.mse_loss(rec[obs], target[obs])


def _sample_observed_indices(obs, max_samples):
    idx = torch.where(obs)[0]
    if idx.numel() > max_samples:
        perm = torch.randperm(idx.numel(), device=idx.device)[:max_samples]
        idx = idx[perm]
    return idx


def _compute_q_p(model, z_fused):
    q = model.soft_assignment(z_fused)
    q = torch.clamp(q, min=EPS)
    q = q / (q.sum(dim=1, keepdim=True) + EPS)
    p = model.target_distribution(q)
    return q, p


def run_train(model, data, config, device):
    """GCMIDA training.

    Required data:
      data['X']: masked input features used by encoders.
      data['X_raw']: original complete features used only as reconstruction targets on observed samples.
      data['Y']: labels for evaluation.
      data['A']: observed-only adjacency matrices.
      data['mask']: indicator matrix M.
    """
    X_list = data['X']
    X_raw = data.get('X_raw', X_list)
    y_true = data['Y']
    adj_list, mask = data['A'], data['mask']

    x1, x2 = X_list[0].to(device), X_list[1].to(device)
    x1_raw, x2_raw = X_raw[0].to(device), X_raw[1].to(device)
    adj1, adj2 = adj_list[0].to(device), adj_list[1].to(device)
    mask = mask.to(device).int()

    y_true_np = y_true.detach().cpu().numpy() if isinstance(y_true, torch.Tensor) else y_true

    obs1 = mask[:, 0].bool()
    obs2 = mask[:, 1].bool()

    epochs = config['training']['epoch']
    print_num = config.get('print_num', 50)
    temperature = config['training'].get('temperature', 0.2)

    lambda_rec = config['training'].get('lambda_rec', 0.0)
    lambda_mmi = config['training'].get('lambda_mmi', 0.0)
    lambda_mmd = config['training'].get('lambda_mmd', 0.0)
    lambda_dec = config['training'].get('lambda_kl_dec', 1.0)
    lambda_hc = config['training'].get('lambda_kl_hc', 0.1)
    hc_warmup_epoch = config['training'].get('hc_warmup_epoch', 100)

    use_cluster_update = config['training'].get('use_cluster_update', True)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['lr'])
    best_metrics = {'acc': 0.0, 'nmi': 0.0, 'ari': 0.0}

    for epoch in range(epochs + 1):
        model.train()

        h1, h2, z1, z2, z_fused, rec1, rec2 = model(x1, x2, adj1, adj2, mask)

        # Reconstruction loss: only observed samples in each view.
        loss_rec = _observed_mse(rec1, x1_raw, obs1) + _observed_mse(rec2, x2_raw, obs2)

        # MMI and MMD: only observed samples Omega_v.
        max_mmi_samples = min(128, z1.size(0))
        max_mmd_samples = min(128, z1.size(0))

        loss_mmi = z1.new_tensor(0.0)
        loss_mmd = z1.new_tensor(0.0)

        idx1 = _sample_observed_indices(obs1, max_mmi_samples)
        idx2 = _sample_observed_indices(obs2, max_mmi_samples)

        if idx1.numel() > 1:
            loss_mmi = loss_mmi + MMI(z1[idx1], z_fused[idx1], temperature=temperature)
        if idx2.numel() > 1:
            loss_mmi = loss_mmi + MMI(z2[idx2], z_fused[idx2], temperature=temperature)

        idx1_mmd = _sample_observed_indices(obs1, max_mmd_samples)
        idx2_mmd = _sample_observed_indices(obs2, max_mmd_samples)

        if idx1_mmd.numel() > 1:
            loss_mmd = loss_mmd + MMD(z1[idx1_mmd], z_fused[idx1_mmd])
        if idx2_mmd.numel() > 1:
            loss_mmd = loss_mmd + MMD(z2[idx2_mmd], z_fused[idx2_mmd])

        # Dual KL clustering objective.
        q, p = _compute_q_p(model, z_fused)

        loss_kl_dec = F.kl_div(q.log(), p, reduction='batchmean')

        y_hard = torch.argmax(q, dim=1)
        y_onehot = F.one_hot(y_hard, num_classes=model.n_clusters).float()

        y_hc = torch.maximum(q.detach(), y_onehot)
        y_hc = y_hc / (y_hc.sum(dim=1, keepdim=True) + EPS)
        y_hc = torch.clamp(y_hc, min=EPS)

        loss_kl_hc = F.kl_div(q.log(), y_hc.detach(), reduction='batchmean')

        if epoch < hc_warmup_epoch:
            lambda_hc_eff = 0.0
        else:
            lambda_hc_eff = lambda_hc

        loss_clu = lambda_dec * loss_kl_dec + lambda_hc_eff * loss_kl_hc

        loss = (
            lambda_rec * loss_rec
            + lambda_mmi * loss_mmi
            + lambda_mmd * loss_mmd
            + loss_clu
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        # EMA cluster-center update after optimizer.step().
        if use_cluster_update and (lambda_dec > 0 or lambda_hc > 0):
            with torch.no_grad():
                _, _, _, _, z_fused_update, _, _ = model(x1, x2, adj1, adj2, mask)
                q_update, p_update = _compute_q_p(model, z_fused_update)
                model.update_cluster_center(p_update.detach(), z_fused_update.detach())
                model.update_target_ema(p_update.detach())

        if epoch % print_num == 0 or epoch == epochs:
            print(
                f"Epoch: {epoch}/{epochs} | Loss: {loss.item():.4f}, "
                f"REC: {loss_rec.item():.4f}, MMI: {loss_mmi.item():.4f}, "
                f"MMD: {loss_mmd.item():.4f}, KL_DEC: {loss_kl_dec.item():.6f}, "
                f"KL_HC: {loss_kl_hc.item():.6f}"
            )

            # KMeans evaluation only. Q results are not printed or used as final reported metrics.
            z_fused_np = z_fused.detach().cpu().numpy()
            acc, nmi, ari = evaluation(z_fused_np, y_true_np, model.n_clusters)

            if acc > best_metrics['acc']:
                best_metrics['acc'] = acc
                best_metrics['nmi'] = nmi
                best_metrics['ari'] = ari

    return best_metrics['acc'], best_metrics['nmi'], best_metrics['ari']