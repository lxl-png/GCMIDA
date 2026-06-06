import numpy as np
import torch


def setup_seed(seed):
    """固定随机种子，保证可复现"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def initialize(X, num_clusters):
    """随机初始化聚类中心"""
    num_samples = len(X)
    indices = np.random.choice(num_samples, num_clusters, replace=False)
    initial_state = X[indices]
    return initial_state


def pairwise_distance(data1, data2, device):
    """欧式距离"""
    data1, data2 = data1.to(device), data2.to(device)
    A = data1.unsqueeze(1)   # (N,1,D)
    B = data2.unsqueeze(0)   # (1,K,D)
    dis = (A - B) ** 2
    return dis.sum(dim=-1)   # (N,K)


def pairwise_cosine(data1, data2, device):
    """余弦距离"""
    data1, data2 = data1.to(device), data2.to(device)
    A = data1.unsqueeze(1)
    B = data2.unsqueeze(0)
    A_norm = A / (A.norm(dim=-1, keepdim=True) + 1e-8)
    B_norm = B / (B.norm(dim=-1, keepdim=True) + 1e-8)
    cosine = (A_norm * B_norm).sum(dim=-1)  # (N,K)
    return 1 - cosine


def kmeans(X, num_clusters, distance='euclidean', tol=1e-4,
           device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
    """
    GPU KMeans 聚类
    :param X: (torch.tensor) 特征矩阵 (N,D)
    :param num_clusters: 聚类簇数
    :param distance: 'euclidean' or 'cosine'
    :param tol: 收敛阈值
    :param device: torch.device
    :return: (labels, centers)
    """
    X = X.float().to(device)

    if distance == 'euclidean':
        pairwise_distance_function = pairwise_distance
    elif distance == 'cosine':
        pairwise_distance_function = pairwise_cosine
    else:
        raise NotImplementedError

    # 初始化中心（多次尝试，取最佳）
    dis_min = float('inf')
    initial_state_best = None
    for _ in range(20):
        init_state = initialize(X, num_clusters)
        dis = pairwise_distance_function(X, init_state, device).sum()
        if dis < dis_min:
            dis_min = dis
            initial_state_best = init_state

    centers = initial_state_best.clone()
    iteration = 0
    while True:
        dis = pairwise_distance_function(X, centers, device)
        labels = torch.argmin(dis, dim=1)

        prev_centers = centers.clone()
        for k in range(num_clusters):
            idx = torch.nonzero(labels == k, as_tuple=False).squeeze()
            if idx.numel() > 0:  # 避免空簇
                centers[k] = X[idx].mean(dim=0)

        # 判断收敛
        center_shift = torch.sum(torch.sqrt(torch.sum((centers - prev_centers) ** 2, dim=1)))
        iteration += 1
        if iteration > 500 or center_shift ** 2 < tol:
            break

    return labels.cpu(), centers
