# import numpy as np
# import sklearn.metrics as metrics
# import sys
# from munkres import Munkres
#
#
# def classification_metric(y_true, y_pred, average='macro', verbose=True, decimals=4):
#     # confusion matrix
#     confusion_matrix = metrics.confusion_matrix(y_true, y_pred)
#     # ACC
#     accuracy = metrics.accuracy_score(y_true, y_pred)
#     accuracy = np.round(accuracy, decimals)
#
#     # precision
#     precision = metrics.precision_score(y_true, y_pred, average=average)
#     precision = np.round(precision, decimals)
#
#     # recall
#     recall = metrics.recall_score(y_true, y_pred, average=average)
#     recall = np.round(recall, decimals)
#
#     # F-score
#     f_score = metrics.f1_score(y_true, y_pred, average=average)
#     f_score = np.round(f_score, decimals)
#
#     return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f_measure': f_score}, confusion_matrix
#
#
# def calculate_cost_matrix(C, n_clusters):
#     cost_matrix = np.zeros((n_clusters, n_clusters))
#
#     # cost_matrix[i,j] will be the cost of assigning cluster i to label j
#     for j in range(n_clusters):
#         s = np.sum(C[:, j])  # number of examples in cluster i
#         for i in range(n_clusters):
#             t = C[i, j]
#             cost_matrix[j, i] = s - t
#     return cost_matrix
#
#
# def get_cluster_labels_from_indices(indices):
#     n_clusters = len(indices)
#     clusterLabels = np.zeros(n_clusters)
#     for i in range(n_clusters):
#         clusterLabels[i] = indices[i][1]
#     return clusterLabels
#
#
# def get_y_preds(y_true, cluster_assignments, n_clusters):
#     """Computes the predicted labels, where label assignments now
#         correspond to the actual labels in y_true (as estimated by Munkres)
#
#         Args:
#             cluster_assignments: array of labels, outputted by kmeans
#             y_true:              true labels
#             n_clusters:          number of clusters in the dataset
#
#         Returns:
#             a tuple containing the accuracy and confusion matrix, in that order
#     """
#     confusion_matrix = metrics.confusion_matrix(y_true, cluster_assignments, labels=None)
#     # compute accuracy based on optimal 1:1 assignment of clusters to labels
#     cost_matrix = calculate_cost_matrix(confusion_matrix, n_clusters)
#     indices = Munkres().compute(cost_matrix)
#     kmeans_to_true_cluster_labels = get_cluster_labels_from_indices(indices)
#
#     if np.min(cluster_assignments) != 0:
#         cluster_assignments = cluster_assignments - np.min(cluster_assignments)
#     y_pred = kmeans_to_true_cluster_labels[cluster_assignments]
#     return y_pred
#
#
# def clustering_metric(y_true, y_pred, n_clusters, verbose=True, decimals=4):
#     y_pred_ajusted = get_y_preds(y_true, y_pred, n_clusters)
#
#     classification_metrics, confusion_matrix = classification_metric(y_true, y_pred_ajusted)
#
#     # AMI
#     ami = metrics.adjusted_mutual_info_score(y_true, y_pred)
#     ami = np.round(ami, decimals)
#     # NMI
#     nmi = metrics.normalized_mutual_info_score(y_true, y_pred)
#     nmi = np.round(nmi, decimals)
#     # ARI
#     ari = metrics.adjusted_rand_score(y_true, y_pred)
#     ari = np.round(ari, decimals)
#
#     return dict({'AMI': ami, 'NMI': nmi, 'ARI': ari}, **classification_metrics), confusion_matrix
#
#
# def get_cluster_sols(x, cluster_obj=None, ClusterClass=None, n_clusters=None, init_args={}):
#     """Using either a newly instantiated ClusterClass or a provided cluster_obj, generates
#         cluster assignments based on input data.
#
#         Args:
#             x: the points with which to perform clustering
#             cluster_obj: a pre-fitted instance of a clustering class,如初始化好的kmeans类
#             ClusterClass: a reference to the sklearn clustering class, necessary
#               if instantiating a new clustering class
#             n_clusters: number of clusters in the dataset, necessary
#                         if instantiating new clustering class
#             init_args: any initialization arguments passed to ClusterClass
#
#         Returns:
#             a tuple containing the label assignments and the clustering object
#     """
#     # if provided_cluster_obj is None, we must have both ClusterClass and n_clusters
#     assert not (cluster_obj is None and (ClusterClass is None or n_clusters is None))
#     if cluster_obj is None:
#         cluster_obj = ClusterClass(n_clusters, **init_args)
#         for _ in range(10):
#             try:
#                 cluster_obj.fit(x)
#                 break
#             except:
#                 print("Unexpected error:", sys.exc_info())
#         else:
#             return np.zeros((len(x),)), cluster_obj
#
#     cluster_assignments = cluster_obj.predict(x)
#     return cluster_assignments, cluster_obj
#
#
# def evaluation(y_pred, y_true, accumulated_metrics=None):
#     n_clusters = np.size(np.unique(y_true))
#     if np.min(y_true) == 1:
#         y_true = y_true - 1
#     scores, _ = clustering_metric(y_true, y_pred, n_clusters)
#     if accumulated_metrics is not None:
#         accumulated_metrics['acc'].append(scores['accuracy'])
#         accumulated_metrics['nmi'].append(scores['NMI'])
#         accumulated_metrics['ARI'].append(scores['ARI'])
#         accumulated_metrics['f-mea'].append(scores['f_measure'])
#     return scores




import os
import numpy as np
import sklearn.metrics as metrics
from sklearn.cluster import KMeans
from munkres import Munkres

# 控制线程，避免 MKL / OMP 抢资源
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"


def classification_metric(y_true, y_pred, average='macro', decimals=4):
    accuracy = np.round(metrics.accuracy_score(y_true, y_pred), decimals)
    precision = np.round(metrics.precision_score(y_true, y_pred, average=average, zero_division=0), decimals)
    recall = np.round(metrics.recall_score(y_true, y_pred, average=average, zero_division=0), decimals)
    f_score = np.round(metrics.f1_score(y_true, y_pred, average=average, zero_division=0), decimals)
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f_measure': f_score
    }


def calculate_cost_matrix(C, n_clusters):
    cost_matrix = np.zeros((n_clusters, n_clusters))
    for j in range(n_clusters):
        s = np.sum(C[:, j])
        for i in range(n_clusters):
            t = C[i, j]
            cost_matrix[j, i] = s - t
    return cost_matrix


def get_cluster_labels_from_indices(indices):
    n_clusters = len(indices)
    cluster_labels = np.zeros(n_clusters, dtype=int)
    for i in range(n_clusters):
        cluster_labels[i] = indices[i][1]
    return cluster_labels


def get_y_preds(y_true, cluster_assignments, n_clusters):
    # 强制转为一维 int 向量
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    cluster_assignments = np.asarray(cluster_assignments).reshape(-1).astype(int)

    confusion_matrix = metrics.confusion_matrix(y_true, cluster_assignments)
    cost_matrix = calculate_cost_matrix(confusion_matrix, n_clusters)
    indices = Munkres().compute(cost_matrix)
    kmeans_to_true_labels = get_cluster_labels_from_indices(indices)

    if np.min(cluster_assignments) != 0:
        cluster_assignments = cluster_assignments - np.min(cluster_assignments)

    y_pred = kmeans_to_true_labels[cluster_assignments]
    return y_pred


def clustering_metric(y_true, y_pred, n_clusters, decimals=4):
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)

    y_pred_adjusted = get_y_preds(y_true, y_pred, n_clusters)
    classification_metrics = classification_metric(y_true, y_pred_adjusted)

    ami = np.round(metrics.adjusted_mutual_info_score(y_true, y_pred), decimals)
    nmi = np.round(metrics.normalized_mutual_info_score(y_true, y_pred), decimals)
    ari = np.round(metrics.adjusted_rand_score(y_true, y_pred), decimals)

    scores = {
        'acc': classification_metrics['accuracy'],
        'nmi': nmi,
        'ari': ari
    }
    return scores


def evaluation(x, y_true, n_clusters=None, accumulated_metrics=None):
    """
    x: 模型输出的嵌入特征 (z_fused)
    y_true: 真实标签 (确保 shape (N,))
    """
    x = np.array(x)
    y_true = np.array(y_true).flatten()  # ✅ 保证一维

    if n_clusters is None:
        n_clusters = len(np.unique(y_true))

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
    y_pred = kmeans.fit_predict(x)

    scores = clustering_metric(y_true, y_pred, n_clusters)

    # 累积指标
    if accumulated_metrics is not None:
        if 'acc' not in accumulated_metrics:
            accumulated_metrics['acc'] = []
            accumulated_metrics['nmi'] = []
            accumulated_metrics['ari'] = []
        accumulated_metrics['acc'].append(scores['acc'])
        accumulated_metrics['nmi'].append(scores['nmi'])
        accumulated_metrics['ari'].append(scores['ari'])

    return scores['acc'], scores['nmi'], scores['ari']
