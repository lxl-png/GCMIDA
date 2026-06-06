import torch
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import scipy.sparse as sp


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse FloatTensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_mx.data.astype(np.float32))
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def normalization_adj(adjacency, add_self_loop=True):
    """Compute D^{-1/2}(A+I)D^{-1/2}."""
    if add_self_loop:
        adjacency = adjacency + sp.eye(adjacency.shape[0], dtype=np.float32)

    degree = np.array(adjacency.sum(1)).reshape(-1)
    degree = np.maximum(degree, 1e-12)
    d_hat = sp.diags(np.power(degree, -0.5))
    L = d_hat.dot(adjacency).dot(d_hat).tocoo()

    indices = torch.from_numpy(np.vstack((L.row, L.col))).long()
    values = torch.from_numpy(L.data.astype(np.float32))
    return torch.sparse.FloatTensor(indices, values, L.shape)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def get_similarity_matrix(features, method='cos'):
    """Cosine similarity with optional PCA for high-dimensional features."""
    features = _to_numpy(features).astype(np.float32)

    if features.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float32)

    # PCA requires n_components <= min(n_samples, n_features)
    if features.shape[1] > 128 and features.shape[0] > 2:
        n_components = min(64, features.shape[0] - 1, features.shape[1])
        if n_components >= 1:
            features = PCA(n_components=n_components, random_state=0).fit_transform(features)

    if method == 'cos':
        features = normalize(features, axis=1)
        sim = np.dot(features, features.T)
    else:
        raise ValueError("Only 'cos' method is supported.")
    return sim.astype(np.float32)


def build_knn_graph(sim, topk=10):
    """Build directed KNN edges from a similarity matrix."""
    n = sim.shape[0]
    if n <= 1:
        return np.empty((0, 2), dtype=np.int32)

    k = min(topk, n - 1)
    edges = []
    for i in range(n):
        idx = np.argpartition(sim[i], -(k + 1))[-(k + 1):]  # include self
        for j in idx:
            if i != j:
                edges.append([i, j])
    return np.asarray(edges, dtype=np.int32)


def graph2adj(edges_unordered, n, self_join=True):
    """Convert edge list to raw and normalized adjacency matrices."""
    edges_unordered = np.asarray(edges_unordered, dtype=np.int32)

    if edges_unordered.size == 0:
        adj = sp.coo_matrix((n, n), dtype=np.float32)
    else:
        adj = sp.coo_matrix(
            (np.ones(edges_unordered.shape[0], dtype=np.float32),
             (edges_unordered[:, 0], edges_unordered[:, 1])),
            shape=(n, n),
            dtype=np.float32,
        )

    # Symmetrize feature-based edges.
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

    raw_adj = sparse_mx_to_torch_sparse_tensor(adj + sp.eye(n, dtype=np.float32) if self_join else adj)
    norm_adj = normalization_adj(adj, add_self_loop=self_join)
    return norm_adj, raw_adj


def get_adjacency(features, topk=10, self_join=True):
    """Build a standard KNN graph from all samples. Kept for compatibility."""
    features_np = _to_numpy(features).astype(np.float32)
    sim = get_similarity_matrix(features_np, method='cos')
    edges = build_knn_graph(sim, topk)
    return graph2adj(edges, features_np.shape[0], self_join=self_join)


def get_observed_adjacency(features, view_mask, topk=10, self_join=True):
    """Build a view-specific KNN graph only from observed samples.

    This implements the paper setting:
      - KNN search is performed only within Omega_v = {i | m_iv = 1}.
      - Missing samples do not produce feature-based edges in A^(v).
      - The returned adjacency is still N x N; missing nodes only keep self-loops.
    """
    features_np = _to_numpy(features).astype(np.float32)
    mask_np = _to_numpy(view_mask).reshape(-1).astype(bool)
    n = features_np.shape[0]

    if mask_np.shape[0] != n:
        raise ValueError(f"view_mask length {mask_np.shape[0]} does not match sample size {n}.")

    obs_idx = np.where(mask_np)[0]
    if obs_idx.size <= 1:
        return graph2adj(np.empty((0, 2), dtype=np.int32), n, self_join=self_join)

    obs_features = features_np[obs_idx]
    sim = get_similarity_matrix(obs_features, method='cos')
    local_edges = build_knn_graph(sim, topk)

    if local_edges.size == 0:
        global_edges = np.empty((0, 2), dtype=np.int32)
    else:
        global_edges = np.column_stack([
            obs_idx[local_edges[:, 0]],
            obs_idx[local_edges[:, 1]],
        ]).astype(np.int32)

    return graph2adj(global_edges, n, self_join=self_join)


def get_miss_adjacency(features1, features2, mask, topk=10):
    """Legacy relational-transfer adjacency. Not recommended for paper-aligned GCMIDA."""
    features1_np = _to_numpy(features1).astype(np.float32)
    features2_np = _to_numpy(features2).astype(np.float32)
    mask_np = _to_numpy(mask).astype(bool)

    sim1 = get_similarity_matrix(features1_np, 'cos')
    sim2 = get_similarity_matrix(features2_np, 'cos')

    miss1 = (mask_np[:, 0] == False)
    miss2 = (mask_np[:, 1] == False)
    sim1[:, miss1] = 0
    sim1[miss1, :] = sim2[miss1, :]
    sim2[:, miss2] = 0
    sim2[miss2, :] = sim1[miss2, :]

    edges1 = build_knn_graph(sim1, topk)
    edges2 = build_knn_graph(sim2, topk)
    n = features1_np.shape[0]
    adj1, raw_adj1 = graph2adj(edges1, n)
    adj2, raw_adj2 = graph2adj(edges2, n)
    return adj1, raw_adj1, adj2, raw_adj2
