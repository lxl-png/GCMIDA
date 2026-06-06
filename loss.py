# import math
# import sys
# import torch
# import torch.nn.functional as F
# import torch.nn as nn
#
# EPS = sys.float_info.epsilon
#
#
# class InstanceLoss(nn.Module):
#     """实例级别的对比损失"""
#     def __init__(self, batch_size, temperature, device):
#         super(InstanceLoss, self).__init__()
#         self.batch_size = batch_size
#         self.temperature = temperature
#         self.device = device
#
#         self.mask = self.mask_correlated_samples(batch_size)
#         self.criterion = nn.CrossEntropyLoss(reduction="sum")
#
#     def mask_correlated_samples(self, batch_size):
#         N = 2 * batch_size
#         mask = torch.ones((N, N))
#         mask = mask.fill_diagonal_(0)
#         for i in range(batch_size):
#             mask[i, batch_size + i] = 0
#             mask[batch_size + i, i] = 0
#         mask = mask.bool()
#         return mask
#
#     def forward(self, z_i, z_j):
#         N = 2 * self.batch_size
#         z = torch.cat((z_i, z_j), dim=0)
#
#         sim = torch.matmul(z, z.T) / self.temperature
#         sim_i_j = torch.diag(sim, self.batch_size)
#         sim_j_i = torch.diag(sim, -self.batch_size)
#
#         positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
#         negative_samples = sim[self.mask].reshape(N, -1)
#
#         labels = torch.zeros(N).to(positive_samples.device).long()
#         logits = torch.cat((positive_samples, negative_samples), dim=1)
#         loss = self.criterion(logits, labels)
#         loss /= N
#
#         return loss
#
#
# class ClusterLoss(nn.Module):
#     """类簇级别的对比损失"""
#     def __init__(self, class_num, temperature, device):
#         super(ClusterLoss, self).__init__()
#         self.class_num = class_num
#         self.temperature = temperature
#         self.device = device
#
#         self.mask = self.mask_correlated_clusters(class_num)
#         self.criterion = nn.CrossEntropyLoss(reduction="sum")
#         self.similarity_f = nn.CosineSimilarity(dim=2)
#
#     def mask_correlated_clusters(self, class_num):
#         N = 2 * class_num
#         mask = torch.ones((N, N))
#         mask = mask.fill_diagonal_(0)
#         for i in range(class_num):
#             mask[i, class_num + i] = 0
#             mask[class_num + i, i] = 0
#         mask = mask.bool()
#         return mask
#
#     def forward(self, c_i, c_j, alpha=1.0):
#         p_i = c_i.sum(0).view(-1)
#         p_i /= p_i.sum()
#         ne_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()
#         p_j = c_j.sum(0).view(-1)
#         p_j /= p_j.sum()
#         ne_j = math.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()
#         ne_loss = ne_i + ne_j
#
#         c_i = c_i.t()
#         c_j = c_j.t()
#         N = 2 * self.class_num
#         c = torch.cat((c_i, c_j), dim=0)
#
#         sim = self.similarity_f(c.unsqueeze(1), c.unsqueeze(0)) / self.temperature
#         sim_i_j = torch.diag(sim, self.class_num)
#         sim_j_i = torch.diag(sim, -self.class_num)
#
#         positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
#         negative_clusters = sim[self.mask].reshape(N, -1)
#
#         labels = torch.zeros(N).to(positive_clusters.device).long()
#         logits = torch.cat((positive_clusters, negative_clusters), dim=1)
#         loss = self.criterion(logits, labels)
#         loss /= N
#
#         return loss + alpha * ne_loss
#
#
#
# def JS_divergence(p, q, ):
#     """计算两个分布之间的JS散度"""
#     mean = 0.5 * (p + q)
#     mean = torch.where(mean < EPS, torch.tensor([EPS], device=mean.device), mean)
#     js_div = 0.5 * (F.kl_div(mean.log(), p, reduction='batchmean') + F.kl_div(mean.log(), q, reduction='batchmean'))
#     return js_div
#
#
# def SimCLRLoss(ps, temp=0.1, large_num=1e9):
#     """SimClr对比损失"""
#     n = ps.size(0) // 2
#     h1, h2 = ps[:n], ps[n:]
#     h2 = torch.nn.functional.normalize(h2, p=2, dim=1)
#     h1 = torch.nn.functional.normalize(h1, p=2, dim=1)
#
#     labels = torch.arange(0, n, device=ps.device, dtype=torch.long)
#     masks = torch.eye(n, device=ps.device)
#
#     logits_aa = ((h1 @ h1.t()) / temp) - masks * large_num
#     logits_bb = ((h2 @ h2.t()) / temp) - masks * large_num
#
#     logits_ab = (h1 @ h2.t()) / temp
#     logits_ba = (h2 @ h1.t()) / temp
#
#     loss_a = torch.nn.functional.cross_entropy(torch.cat((logits_ab, logits_aa), dim=1), labels)
#     loss_b = torch.nn.functional.cross_entropy(torch.cat((logits_ba, logits_bb), dim=1), labels)
#     loss = (loss_a + loss_b)
#     return loss
#
#
# def SimSiamLoss(h, hs, p, ps):
#     """h为project后的特征，p为predict特征"""
#     loss1 = - F.cosine_similarity(p, hs.detach(), dim=-1).mean()
#     loss2 = - F.cosine_similarity(ps, h.detach(), dim=-1).mean()
#     return 0.5 * (loss1 + loss2)
#


import math
import sys
import torch
import torch.nn.functional as F
import torch.nn as nn

EPS = sys.float_info.epsilon

def SimCLRLoss(ps, temp=0.1, large_num=1e9):
    """SimClr对比损失"""
    n = ps.size(0) // 2
    h1, h2 = ps[:n], ps[n:]
    h2 = torch.nn.functional.normalize(h2, p=2, dim=1)
    h1 = torch.nn.functional.normalize(h1, p=2, dim=1)

    labels = torch.arange(0, n, device=ps.device, dtype=torch.long)
    masks = torch.eye(n, device=ps.device)

    logits_aa = ((h1 @ h1.t()) / temp) - masks * large_num
    logits_bb = ((h2 @ h2.t()) / temp) - masks * large_num

    logits_ab = (h1 @ h2.t()) / temp
    logits_ba = (h2 @ h1.t()) / temp

    loss_a = torch.nn.functional.cross_entropy(torch.cat((logits_ab, logits_aa), dim=1), labels)
    loss_b = torch.nn.functional.cross_entropy(torch.cat((logits_ba, logits_bb), dim=1), labels)
    loss = (loss_a + loss_b)
    return loss



def compute_joint(view1, view2):
    """
    计算两视图的联合概率分布
    """
    bn, k = view1.size()
    p_i_j = view1.unsqueeze(2) * view2.unsqueeze(1)  # [batch, k, k]
    p_i_j = p_i_j.sum(dim=0)  # [k, k]
    p_i_j = (p_i_j + p_i_j.t()) / 2.0  # 对称化
    p_i_j = p_i_j / p_i_j.sum()  # 归一化
    return p_i_j


def MMI_stable(view1, view2, lamb=1.0, eps=1e-10, temp=0.07, clamp_min=1e-6, clamp_max=1.0):
    """
    Enhanced Mutual Information Maximization loss.
    保证 joint 值不为 0，控制梯度数值，确保非负。
    """
    # Normalize with temperature
    view1 = F.normalize(view1, dim=1) / temp
    view2 = F.normalize(view2, dim=1) / temp

    batch_size, dim = view1.shape
    p_i_j = compute_joint(view1, view2)  # shape: [dim, dim]

    # 稳定性处理
    p_i_j = torch.clamp(p_i_j, clamp_min, clamp_max)
    p_i = torch.clamp(p_i_j.sum(dim=1, keepdim=True), clamp_min, clamp_max)
    p_j = torch.clamp(p_i_j.sum(dim=0, keepdim=True), clamp_min, clamp_max)

    # 计算信息熵损失项
    log_term = torch.log(p_i_j) - lamb * torch.log(p_i) - lamb * torch.log(p_j)
    loss = - (p_i_j * log_term).sum()

    return loss



def guassian_kernel_mmd(source, target, kernel_mul=2.0, kernel_num=4, fix_sigma=None):
    """
    Gaussian kernel matrix used in MMD
    """
    n_samples = source.size(0) + target.size(0)
    total = torch.cat([source, target], dim=0)  # [n_samples, feat_dim]

    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    L2_distance = ((total0 - total1) ** 2).sum(2)  # [n_samples, n_samples]

    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)

    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

    kernel_val = [torch.exp(-L2_distance / bw_temp) for bw_temp in bandwidth_list]
    return sum(kernel_val)  # Gram matrix
def MMD(source, target, kernel_mul=2.0, kernel_num=4, fix_sigma=None):
    """
    Maximum Mean Discrepancy loss between source and target
    """
    n = source.size(0)
    m = target.size(0)

    kernels = guassian_kernel_mmd(source, target, kernel_mul=kernel_mul,
                                   kernel_num=kernel_num, fix_sigma=fix_sigma)

    XX = kernels[:n, :n]
    YY = kernels[n:, n:]
    XY = kernels[:n, n:]
    YX = kernels[n:, :n]

    XX = XX.sum() / (n * n)
    YY = YY.sum() / (m * m)
    XY = XY.sum() / (n * m)
    YX = YX.sum() / (m * n)

    loss = XX + YY - XY - YX
    return loss
def MMI_SimCLR(z1, z2, temperature=0.2, eps=1e-8):
    """
    SimCLR-style Mutual Information Maximization Loss.
    Args:
        z1: tensor of shape [B, D]
        z2: tensor of shape [B, D]
        temperature: contrastive temperature
    Returns:
        scalar loss
    """
    # Normalize
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    N = z1.size(0)
    representations = torch.cat([z1, z2], dim=0)  # [2N, D]
    similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)
    sim = similarity_matrix / temperature

    # 创建正样本掩码（对角线偏移 N）
    labels = torch.arange(N).to(z1.device)
    labels = torch.cat([labels, labels], dim=0)

    mask = torch.eye(2 * N, dtype=torch.bool).to(z1.device)
    sim = sim.masked_fill(mask, -9e15)

    # 构造正样本索引
    positives = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z1.device)
    logits = sim
    loss = F.cross_entropy(logits, positives)

    return loss




