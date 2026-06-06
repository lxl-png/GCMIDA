# import os
# import random
# import sys
# import h5py
# import numpy as np
# import scipy.io as sio
# from scipy import sparse
# from utils import util
# import math
#
#
# def load_data(config, train_dir=False):
#     data_name = config['dataset']
#     X_list = []
#     Y_list = []
#     main_dir = sys.path[0]
#     if train_dir:
#         main_dir = os.path.join(main_dir, '../')
#
#     if data_name in ['Scene_15']:
#         mat = sio.loadmat(os.path.join(main_dir, 'data', 'Scene_15.mat'))
#         X = mat['X'][0]
#         X_list.append(X[2].astype('float32'))  # 40
#         X_list.append(X[1].astype('float32'))  # 59
#         Y_list.append(np.squeeze(mat['Y']))
#         Y_list.append(np.squeeze(mat['Y']))
#     elif data_name in ['LandUse_21']:
#         mat = sio.loadmat(os.path.join(main_dir, 'data', 'LandUse_21.mat'))
#         train_x = []
#         train_x.append(sparse.csr_matrix(mat['X'][0, 0]).A)  # 20
#         train_x.append(sparse.csr_matrix(mat['X'][0, 1]).A)  # 59
#         train_x.append(sparse.csr_matrix(mat['X'][0, 2]).A)  # 40
#         index = random.sample(range(train_x[0].shape[0]), 2100)  # 30000
#         for view in [1, 2]:
#             x = train_x[view][index].astype('float32')
#             y = np.squeeze(mat['Y']).astype('int')[index]
#             X_list.append(x)
#             Y_list.append(y)
#     elif data_name in ['Caltech101_7']:
#             import h5py
#             from sklearn.preprocessing import MinMaxScaler
#             import torch
#
#             data_path = os.path.join(main_dir, 'data', 'Caltech101_7.mat')
#             if not os.path.exists(data_path):
#                 raise FileNotFoundError(f'数据文件未找到: {data_path}')
#
#             with h5py.File(data_path, 'r') as f:
#                 X_mat = f['X']  # object array (1,5)
#                 Y = np.array(f['Y']).squeeze()  # 标签
#
#                 # 读取每个视图
#                 X_raw = []
#                 for i in range(X_mat.shape[1]):
#                     ref = X_mat[0, i]
#                     data = np.array(f[ref]).T  # 转置成 (n_samples, n_features)
#                     X_raw.append(data)
#
#             # 打乱索引
#             index = np.arange(Y.shape[0])
#             np.random.seed(101)
#             np.random.shuffle(index)
#             X_shuffled = [view[index] for view in X_raw]
#             Y_shuffled = Y[index]
#
#             # 归一化每个视图
#             X_scaled = []
#             for view in X_shuffled:
#                 scaler = MinMaxScaler()
#                 X_scaled.append(scaler.fit_transform(view))
#
#             # 方案 1：直接存储 NumPy 数组（推荐）
#             X_list.extend(X_scaled)  # 不转 Tensor
#             Y_list.append(Y_shuffled)  # 不转 Tensor
#     elif data_name in ['BDGP']:
#         data_path = os.path.join(main_dir, 'data', 'BDGP.mat')
#         if not os.path.exists(data_path):
#             raise FileNotFoundError(f'数据文件未找到: {data_path}')
#         mat = sio.loadmat(data_path)
#         x1 = mat['X1'].astype('float32')
#         x2 = mat['X2'].astype('float32')
#         Y = mat['Y'].squeeze()
#         num_samples = Y.shape[0]
#         index = np.arange(num_samples)
#         np.random.seed(num_samples)
#         np.random.shuffle(index)
#         xx1 = x1[index]
#         xx2 = x2[index]
#         yy = Y[index]
#         from sklearn import preprocessing
#         scaler = preprocessing.MinMaxScaler()
#         xx1 = scaler.fit_transform(xx1)
#         xx2 = scaler.fit_transform(xx2)
#         X_list.extend([xx1, xx2])
#         Y_list.append(np.squeeze(yy).astype('int'))
#     elif data_name in ['Reuters_dim10']:
#         data_path = os.path.join(main_dir, 'data', 'Reuters_dim10.mat')
#         if not os.path.exists(data_path):
#             raise FileNotFoundError(f'数据文件未找到: {data_path}')
#         mat = sio.loadmat(data_path)
#
#         # 读取训练集和测试集的前两个视图
#         X_train = mat['x_train'][:2]  # shape=(2, 9379, 10)
#         X_test = mat['x_test'][:2]  # shape=(2, N_test, 10)
#         Y_train = mat['y_train']  # shape=(1, 9379)
#         Y_test = mat['y_test']  # shape=(1, N_test)
#
#         # 拼接训练集和测试集
#         X_all = []
#         for v in range(X_train.shape[0]):  # 只循环前两个视图
#             x_tr = X_train[v]  # (9379, 10)
#             x_te = X_test[v]  # (N_test, 10)
#             X_all.append(np.vstack([x_tr, x_te]))  # (总样本数, 10)
#
#         y_all = np.concatenate([Y_train, Y_test], axis=1)  # (1, 总样本数)
#         y_all = np.squeeze(y_all).astype('int')
#
#         # 打乱顺序
#         num_samples = y_all.shape[0]
#         index = np.arange(num_samples)
#         np.random.seed(num_samples)  # 用样本数当随机种子
#         np.random.shuffle(index)
#
#         X_shuffled = []
#         for v in range(len(X_all)):
#             X_shuffled.append(X_all[v][index])
#         y_shuffled = y_all[index]
#
#         # 归一化
#         from sklearn.preprocessing import MinMaxScaler
#         scaler = MinMaxScaler()
#         for v in range(len(X_shuffled)):
#             X_shuffled[v] = scaler.fit_transform(X_shuffled[v])
#
#         # 保存到 X_list 和 Y_list（只含前两个视图）
#         X_list.extend(X_shuffled)
#         Y_list.append(y_shuffled)
#
#     elif data_name in ['cub_googlenet_doc2vec_c10']:
#         data_path = os.path.join(main_dir, 'data', 'cub_googlenet_doc2vec_c10.mat')
#         if not os.path.exists(data_path):
#             raise FileNotFoundError(f'数据文件未找到: {data_path}')
#
#         mat = sio.loadmat(data_path)
#         X = mat['X'][0]           # (1, 2) → 两个视图
#         Y = np.squeeze(mat['gt']) # 标签
#
#         # 提取两个视图
#         x1 = X[0].astype('float32')  # GoogLeNet 特征 (600, 1024)
#         x2 = X[1].astype('float32')  # Doc2Vec 特征 (600, 300)
#
#         # 打乱索引
#         num_samples = Y.shape[0]
#         index = np.arange(num_samples)
#         np.random.seed(num_samples)
#         np.random.shuffle(index)
#
#         xx1 = x1[index]
#         xx2 = x2[index]
#         yy = Y[index]
#
#         # 归一化
#         from sklearn.preprocessing import MinMaxScaler
#         scaler = MinMaxScaler()
#         xx1 = scaler.fit_transform(xx1)
#         xx2 = scaler.fit_transform(xx2)
#
#         # 存入列表
#         X_list.extend([xx1, xx2])
#         Y_list.append(np.squeeze(yy).astype('int'))
#
#     elif data_name in ['Reuters']:
#         data_path = os.path.join(main_dir, 'data', 'Reuters.mat')
#         if not os.path.exists(data_path):
#             raise FileNotFoundError(f'数据文件未找到: {data_path}')
#         mat = sio.loadmat(data_path)
#
#         # ====== 标签 ======
#         Y = np.squeeze(mat['truth']).astype('int')
#         num_samples = Y.shape[0]  # 600
#         num_classes = len(np.unique(Y))
#
#         # ====== 只取前两个视图 ======
#         view_keys = ['EN_EN_sample', 'EN_FR_sample']
#         X_views = []
#         for key in view_keys:
#             X = mat[key].astype('float32')
#             X_views.append(X[:num_samples])  # ✅ 对齐标签长度
#
#         # ====== 打乱索引 ======
#         np.random.seed(600)
#         index = np.arange(num_samples)
#         np.random.shuffle(index)
#         X_shuffled = [view[index] for view in X_views]
#         Y_shuffled = Y[index]
#
#         # ====== 归一化 ======
#         from sklearn.preprocessing import MinMaxScaler
#         X_scaled = []
#         for i, view in enumerate(X_shuffled):
#             scaler = MinMaxScaler()
#             X_scaled.append(scaler.fit_transform(view))
#             print(f"视图{i + 1} ({view_keys[i]}) 已归一化, shape={view.shape}")
#
#         # ====== 存入列表 ======
#         X_list.extend(X_scaled)
#         Y_list.append(Y_shuffled)
#
#
#     elif data_name in ['handwritten-5view']:
#         mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
#         X = mat['X'][0]
#         for view in [1, 4]:
#             X_list.append(X[view].astype('float32'))
#             Y_list.append(np.squeeze(mat['truth']))
#     elif data_name in ['MSRC_v1']:
#         mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
#         for view in ['msr2', 'msr3']:
#             X_list.append(mat[view].astype('float32'))
#             Y_list.append(np.squeeze(mat['truth']))
#     elif data_name in ['NoisyMNIST']:
#         data = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
#         # train = DataSet_NoisyMNIST(data['X1'], data['X2'], data['trainLabel'])
#         tune = DataSet_NoisyMNIST(data['XV1'], data['XV2'], data['tuneLabel'])
#         test = DataSet_NoisyMNIST(data['XTe1'], data['XTe2'], data['testLabel'])
#         X_list.append(np.concatenate([tune.images1, test.images1], axis=0))
#         X_list.append(np.concatenate([tune.images2, test.images2], axis=0))
#         Y_list.append(np.concatenate([np.squeeze(tune.labels[:, 0]), np.squeeze(test.labels[:, 0])]))
#         Y_list.append(np.concatenate([np.squeeze(tune.labels[:, 0]), np.squeeze(test.labels[:, 0])]))
#     else:
#         raise Exception('Undefined data_name')
#     return X_list, Y_list
#
#
# def next_batch(X1, X2, batch_size):
#     # generate next batch, just two views
#     tot = X1.shape[0]
#     total = math.ceil(tot / batch_size) - 1  # fix the last batch
#     if tot % batch_size == 0:
#         total += 1
#
#     for i in range(int(total)):
#         start_idx = i * batch_size
#         end_idx = (i + 1) * batch_size
#         end_idx = min(tot, end_idx)
#         batch_x1 = X1[start_idx: end_idx, ...]
#         batch_x2 = X2[start_idx: end_idx, ...]
#         yield batch_x1, batch_x2, (i + 1)
#
#
# def next_batch_gt(X1, X2, gt, batch_size):
#     # generate next batch with label
#     tot = X1.shape[0]
#     total = math.ceil(tot / batch_size) - 1  # fix the last batch
#     for i in range(int(total) - 1):
#         start_idx = i * batch_size
#         end_idx = (i + 1) * batch_size
#         end_idx = min(tot, end_idx)
#         batch_x1 = X1[start_idx: end_idx, ...]
#         batch_x2 = X2[start_idx: end_idx, ...]
#         gt_now = gt[start_idx: end_idx, ...]
#         yield batch_x1, batch_x2, gt_now, (i + 1)
#
#
# def next_batch_list(X, batch_size):
#     # generate next batch list and X is a list
#     tot = X[0].shape[0]
#     total = math.ceil(tot / batch_size) - 1  # fix the last batch
#     for i in range(int(total)):
#         start_idx = i * batch_size
#         end_idx = (i + 1) * batch_size
#         end_idx = min(tot, end_idx)
#         batch_x_list = []
#         for k in X.shape[0]:
#             batch_x = X[k][start_idx: end_idx, ...]
#             batch_x_list.append(batch_x)
#         yield batch_x_list, (i + 1)
#
#
# class DataSet_NoisyMNIST(object):
#
#     def __init__(self, images1, images2, labels, fake_data=False, one_hot=False, dtype=np.float32):
#         """Construct a DataSet.
#         one_hot arg is used only if fake_data is true.  `dtype` can be either
#         `uint8` to leave the input as `[0, 255]`, or `float32` to rescale into `[0, 1]`.
#         """
#         t = 2
#         if dtype not in (np.uint8, np.float32):
#             raise TypeError('Invalid image dtype %r, expected uint8 or float32' % dtype)
#         if fake_data:
#             self._num_examples = 10000
#             self.one_hot = one_hot
#         else:
#             assert images1.shape[0] == labels.shape[0], (
#                     'images1.shape: %s labels.shape: %s' % (images1.shape, labels.shape))
#             assert images2.shape[0] == labels.shape[0], (
#                     'images2.shape: %s labels.shape: %s' % (images2.shape, labels.shape))
#             self._num_examples = images1.shape[0] // t
#
#             if dtype == np.float32 and images1.dtype != np.float32:
#                 # Convert from [0, 255] -> [0.0, 1.0].
#                 # print("type conversion view 1")
#                 images1 = images1.astype(np.float32)
#
#             if dtype == np.float32 and images2.dtype != np.float32:
#                 # print("type conversion view 2")
#                 images2 = images2.astype(np.float32)
#
#         self._images1 = images1[::t]
#         self._images2 = images2[::t]
#         self._labels = labels[::t]
#         self._epochs_completed = 0
#         self._index_in_epoch = 0
#
#     @property
#     def images1(self):
#         return self._images1
#
#     @property
#     def images2(self):
#         return self._images2
#
#     @property
#     def labels(self):
#         return self._labels
#
#     @property
#     def num_examples(self):
#         return self._num_examples
#
#     @property
#     def epochs_completed(self):
#         return self._epochs_completed
#
#     def next_batch(self, batch_size, fake_data=False):
#         """Return the next `batch_size` examples from this data set."""
#         if fake_data:
#             fake_image = [1] * 784
#             if self.one_hot:
#                 fake_label = [1] + [0] * 9
#             else:
#                 fake_label = 0
#             return [fake_image for _ in range(batch_size)], [fake_image for _ in range(batch_size)], [fake_label for _
#                                                                                                       in range(
#                     batch_size)]
#
#         start = self._index_in_epoch
#         self._index_in_epoch += batch_size
#         if self._index_in_epoch > self._num_examples:
#             # Finished epoch
#             self._epochs_completed += 1
#             # Shuffle the data
#             perm = np.arange(self._num_examples)
#             np.random.shuffle(perm)
#             self._images1 = self._images1[perm]
#             self._images2 = self._images2[perm]
#             self._labels = self._labels[perm]
#             # Start next epoch
#             start = 0
#             self._index_in_epoch = batch_size
#             assert batch_size <= self._num_examples
#
#         end = self._index_in_epoch
#         return self._images1[start:end], self._images2[start:end], self._labels[start:end]



import os
import random
import sys
import h5py
import numpy as np
import scipy.io as sio
from scipy import sparse
from utils import util
import math
from sklearn.decomposition import PCA



# ✅ 设置项目根目录
main_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_data(config, train_dir=False):
    data_name = config['dataset']
    X_list = []
    Y_list = []

    if data_name in ['Scene_15']:
        data_path = os.path.join(main_dir, 'data', 'Scene_15.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')
        mat = sio.loadmat(data_path)
        X = mat['X'][0]
        x1 = X[1]
        x2 = X[0]
        xx1 = np.copy(x1)
        xx2 = np.copy(x2)
        Y = np.copy(mat['Y'])
        index = list(range(4485))
        np.random.seed(4485)
        np.random.shuffle(index)
        for i in range(4485):
            xx1[i] = x1[index[i]]
            xx2[i] = x2[index[i]]
            Y[i] = mat['Y'][index[i]]
        from sklearn import preprocessing
        scaler = preprocessing.MinMaxScaler()
        xx1 = scaler.fit_transform(xx1)
        xx2 = scaler.fit_transform(xx2)
        X_list.extend([xx1, xx2])
        y = np.squeeze(Y).astype('int')
        Y_list.append(y)

    elif data_name in ['LandUse_21']:
        data_path = os.path.join(main_dir, 'data', 'LandUse_21.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')
        mat = sio.loadmat(data_path)
        X = mat['X'][0]
        x1 = X[1]
        x2 = X[0]
        xx1 = np.copy(x1)
        xx2 = np.copy(x2)
        Y = np.copy(mat['Y'])
        index = list(range(2100))
        np.random.seed(2100)
        np.random.shuffle(index)
        for i in range(2100):
            xx1[i] = x1[index[i]]
            xx2[i] = x2[index[i]]
            Y[i] = mat['Y'][index[i]]
        from sklearn import preprocessing
        scaler = preprocessing.MinMaxScaler()
        xx1 = scaler.fit_transform(xx1)
        xx2 = scaler.fit_transform(xx2)
        X_list.extend([xx1, xx2])
        y = np.squeeze(Y).astype('int')
        Y_list.append(y)

    elif data_name in ['handwritten-5view']:
        data_path = os.path.join(main_dir, 'data', 'handwritten-5view.mat')
        mat = sio.loadmat(data_path)
        X = mat['X'][0]
        Y = mat['Y']
        x1 = X[0].astype('float32').T
        x2 = X[1].astype('float32').T
        index = np.arange(Y.shape[0])
        np.random.seed(2000)
        np.random.shuffle(index)
        xx1 = x1[index]
        xx2 = x2[index]
        yy = Y[index]
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        xx1 = scaler.fit_transform(xx1)
        xx2 = scaler.fit_transform(xx2)
        X_list.extend([xx1, xx2])
        Y_list.append(np.squeeze(yy))

    elif data_name in ['MSRC_v1']:
        data_path = os.path.join(main_dir, 'data', 'MSRC_v1.mat')
        mat = sio.loadmat(data_path)
        for view in ['msr2', 'msr3']:
            X_list.append(mat[view].astype('float32'))
            Y_list.append(np.squeeze(mat['truth']))

    elif data_name in ['100leaves']:
        data_path = os.path.join(main_dir, 'data', '100leaves.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')
        mat = sio.loadmat(data_path)
        X = mat['X'][0]
        x1 = X[1]
        x2 = X[0]
        xx1 = np.copy(x1)
        xx2 = np.copy(x2)
        Y = np.copy(mat['Y'])
        index = list(range(1600))
        np.random.seed(1600)
        np.random.shuffle(index)
        for i in range(1600):
            xx1[i] = x1[index[i]]
            xx2[i] = x2[index[i]]
            Y[i] = mat['Y'][index[i]]
        from sklearn import preprocessing
        scaler = preprocessing.MinMaxScaler()
        xx1 = scaler.fit_transform(xx1)
        xx2 = scaler.fit_transform(xx2)
        X_list.extend([xx1, xx2])
        y = np.squeeze(Y).astype('int')
        Y_list.append(y)
    elif data_name in ['Caltech101_7']:
        import h5py
        from sklearn.preprocessing import MinMaxScaler
        import torch

        data_path = os.path.join(main_dir, 'data', 'Caltech101_7.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')

        with h5py.File(data_path, 'r') as f:
            X_mat = f['X']  # object array (1,5)
            Y = np.array(f['Y']).squeeze()  # 标签

            # 读取每个视图
            X_raw = []
            for i in range(X_mat.shape[1]):
                ref = X_mat[0, i]
                data = np.array(f[ref]).T  # 转置成 (n_samples, n_features)
                X_raw.append(data)

        # 打乱索引
        index = np.arange(Y.shape[0])
        np.random.seed(101)
        np.random.shuffle(index)
        X_shuffled = [view[index] for view in X_raw]
        Y_shuffled = Y[index]

        # 归一化每个视图
        X_scaled = []
        for view in X_shuffled:
            scaler = MinMaxScaler()
            X_scaled.append(scaler.fit_transform(view))

        # 转 torch.tensor
        X_list.extend([torch.tensor(view, dtype=torch.float32) for view in X_scaled])
        Y_list.append(torch.tensor(Y_shuffled, dtype=torch.long))

    elif data_name in ['bbcsport_2view']:
        data_path = os.path.join(main_dir, 'data', 'bbcsport_2view.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')

        mat = sio.loadmat(data_path)
        X_raw = mat['data'][0]  # 1x2 object array
        Y_raw = mat['truth'].squeeze()  # shape (num_samples,)

        # 提取两个视图
        X1 = X_raw[0].astype(np.float32)
        X2 = X_raw[1].astype(np.float32)

        # 如果是稀疏矩阵，使用 MaxAbsScaler
        from sklearn.preprocessing import MaxAbsScaler
        scaler1 = MaxAbsScaler()
        scaler2 = MaxAbsScaler()

        # 保留稀疏矩阵格式，如果是 scipy sparse
        if sparse.issparse(X1):
            X1 = scaler1.fit_transform(X1).toarray()
        else:
            X1 = scaler1.fit_transform(X1)

        if sparse.issparse(X2):
            X2 = scaler2.fit_transform(X2).toarray()
        else:
            X2 = scaler2.fit_transform(X2)

        # 转为 torch.tensor
        import torch
        X_list = [torch.tensor(X1, dtype=torch.float32),
                  torch.tensor(X2, dtype=torch.float32)]
        Y_list = [torch.tensor(Y_raw, dtype=torch.long)]

    elif data_name in ['3Sources']:
        data_path = os.path.join(main_dir, 'data', '3Sources.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')
        mat = sio.loadmat(data_path)

        X = mat['X']   # (1,3) object
        Y = mat['gt'].squeeze()  # (169,)

        n_samples = Y.shape[0]
        n_views = X.shape[1]

        # 转置并转 float32
        views = [X[0, v].T.astype('float32') for v in range(n_views)]

        # 打乱顺序
        index = np.arange(n_samples)
        np.random.seed(n_samples)
        np.random.shuffle(index)

        shuffled_views = [view[index] for view in views]
        yy = Y[index]

        # 归一化
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        norm_views = [scaler.fit_transform(view) for view in shuffled_views]

        # 存入结果
        X_list.extend(norm_views)
        Y_list.append(np.squeeze(yy).astype('int'))

    elif data_name in ['BDGP']:
        data_path = os.path.join(main_dir, 'data', 'BDGP.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')
        mat = sio.loadmat(data_path)
        x1 = mat['X1'].astype('float32')
        x2 = mat['X2'].astype('float32')
        Y = mat['Y'].squeeze()
        num_samples = Y.shape[0]
        index = np.arange(num_samples)
        np.random.seed(num_samples)
        np.random.shuffle(index)
        xx1 = x1[index]
        xx2 = x2[index]
        yy  = Y[index]
        from sklearn import preprocessing
        scaler = preprocessing.MinMaxScaler()
        xx1 = scaler.fit_transform(xx1)
        xx2 = scaler.fit_transform(xx2)
        X_list.extend([xx1, xx2])
        Y_list.append(np.squeeze(yy).astype('int'))

    elif data_name in ['WebKB']:
        data_path = os.path.join(main_dir, 'data', 'WebKB.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')
        mat = sio.loadmat(data_path)

        X = mat['data'][0]  # (1,3)，里面有三个矩阵
        Y = mat['gt']  # (203,1)

        # 只取前两个视图
        x1 = X[0].astype('float32').T  # (203, 1703)
        x2 = X[1].astype('float32').T  # (203, 230)

        # 打乱顺序
        num_samples = Y.shape[0]
        index = np.arange(num_samples)
        np.random.seed(num_samples)  # 用样本数作为随机种子
        np.random.shuffle(index)

        xx1 = x1[index]
        xx2 = x2[index]
        yy = Y[index]

        # 归一化
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        xx1 = scaler.fit_transform(xx1)
        xx2 = scaler.fit_transform(xx2)

        # 保存
        X_list.extend([xx1, xx2])
        Y_list.append(np.squeeze(yy).astype('int'))

    elif data_name in ['Reuters_dim10']:
        data_path = os.path.join(main_dir, 'data', 'Reuters_dim10.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')
        mat = sio.loadmat(data_path)

        # 读取训练集和测试集的前两个视图
        X_train = mat['x_train'][:2]  # shape=(2, 9379, 10)
        X_test = mat['x_test'][:2]  # shape=(2, N_test, 10)
        Y_train = mat['y_train']  # shape=(1, 9379)
        Y_test = mat['y_test']  # shape=(1, N_test)

        # 拼接训练集和测试集
        X_all = []
        for v in range(X_train.shape[0]):  # 只循环前两个视图
            x_tr = X_train[v]  # (9379, 10)
            x_te = X_test[v]  # (N_test, 10)
            X_all.append(np.vstack([x_tr, x_te]))  # (总样本数, 10)

        y_all = np.concatenate([Y_train, Y_test], axis=1)  # (1, 总样本数)
        y_all = np.squeeze(y_all).astype('int')

        # 打乱顺序
        num_samples = y_all.shape[0]
        index = np.arange(num_samples)
        np.random.seed(num_samples)  # 用样本数当随机种子
        np.random.shuffle(index)

        X_shuffled = []
        for v in range(len(X_all)):
            X_shuffled.append(X_all[v][index])
        y_shuffled = y_all[index]

        # 归一化
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        for v in range(len(X_shuffled)):
            X_shuffled[v] = scaler.fit_transform(X_shuffled[v])

        # 保存到 X_list 和 Y_list（只含前两个视图）
        X_list.extend(X_shuffled)
        Y_list.append(y_shuffled)
        print(
            f"Reuters_dim10 loaded: view1={X_shuffled[0].shape}, view2={X_shuffled[1].shape}, labels={y_shuffled.shape}")
    elif data_name in ['cub_googlenet_doc2vec_c10']:
        data_path = os.path.join(main_dir, 'data', 'cub_googlenet_doc2vec_c10.mat')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'数据文件未找到: {data_path}')

        mat = sio.loadmat(data_path)

        # X: MATLAB cell -> mat['X'][0] 得到长度为2的 object 数组
        X = mat['X'][0]
        x1 = np.array(X[0], dtype=np.float32)  # view0: (600, 1024)
        x2 = np.array(X[1], dtype=np.float32)  # view1: (600, 300)

        # 标签：CUB 用 gt
        Y = np.copy(mat['gt'])  # shape: (600, 1) 或 (600,)
        Y = np.array(Y).reshape(-1)

        N = Y.shape[0]  # 600

        # 打乱（可复现）
        index = list(range(N))
        np.random.seed(N)  # 和你 LandUse 写法一致：seed=样本数
        np.random.shuffle(index)

        xx1 = np.copy(x1)
        xx2 = np.copy(x2)
        yy = np.copy(Y)

        for i in range(N):
            xx1[i] = x1[index[i]]
            xx2[i] = x2[index[i]]
            yy[i] = Y[index[i]]

        # 归一化到 [0,1]
        from sklearn import preprocessing
        scaler = preprocessing.MinMaxScaler()
        xx1 = scaler.fit_transform(xx1)
        xx2 = scaler.fit_transform(xx2)

        X_list.extend([xx1, xx2])

        # y 统一成 int
        y = np.squeeze(yy).astype('int')
        Y_list.append(y)
        X_shuffled = [xx1, xx2]
        y_shuffled = y

    else:
        raise Exception('Undefined data_name')
    import torch
    X_list = [torch.tensor(x, dtype=torch.float32) for x in X_list]
    Y_list = [torch.tensor(y, dtype=torch.long) for y in Y_list]
    return X_list, Y_list

def next_batch(X1, X2, batch_size):
    # generate next batch, just two views
    tot = X1.shape[0]
    total = math.ceil(tot / batch_size) - 1  # fix the last batch
    if tot % batch_size == 0:
        total += 1

    for i in range(int(total)):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        end_idx = min(tot, end_idx)
        batch_x1 = X1[start_idx: end_idx, ...]
        batch_x2 = X2[start_idx: end_idx, ...]
        yield batch_x1, batch_x2, (i + 1)


def next_batch_gt(X1, X2, gt, batch_size):
    # generate next batch with label
    tot = X1.shape[0]
    total = math.ceil(tot / batch_size) - 1  # fix the last batch
    for i in range(int(total) - 1):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        end_idx = min(tot, end_idx)
        batch_x1 = X1[start_idx: end_idx, ...]
        batch_x2 = X2[start_idx: end_idx, ...]
        gt_now = gt[start_idx: end_idx, ...]
        yield batch_x1, batch_x2, gt_now, (i + 1)


def next_batch_list(X, batch_size):
    # generate next batch list and X is a list
    tot = X[0].shape[0]
    total = math.ceil(tot / batch_size) - 1  # fix the last batch
    for i in range(int(total)):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        end_idx = min(tot, end_idx)
        batch_x_list = []
        for k in X.shape[0]:
            batch_x = X[k][start_idx: end_idx, ...]
            batch_x_list.append(batch_x)
        yield batch_x_list, (i + 1)
class DataSet_NoisyMNIST(object):

    def __init__(self, images1, images2, labels, fake_data=False, one_hot=False, dtype=np.float32):
        """Construct a DataSet.
        one_hot arg is used only if fake_data is true.  `dtype` can be either
        `uint8` to leave the input as `[0, 255]`, or `float32` to rescale into `[0, 1]`.
        """
        if dtype not in (np.uint8, np.float32):
            raise TypeError('Invalid image dtype %r, expected uint8 or float32' % dtype)

        if fake_data:
            self._num_examples = 10000
            self.one_hot = one_hot
        else:
            assert images1.shape[0] == labels.shape[0], (
                'images1.shape: %s labels.shape: %s' % (images1.shape, labels.shape))
            assert images2.shape[0] == labels.shape[0], (
                'images2.shape: %s labels.shape: %s' % (images2.shape, labels.shape))

            self._num_examples = images1.shape[0]  # 使用全部样本，不再除以 2

            # 确保类型一致
            if dtype == np.float32 and images1.dtype != np.float32:
                images1 = images1.astype(np.float32)
            if dtype == np.float32 and images2.dtype != np.float32:
                images2 = images2.astype(np.float32)

        self._images1 = images1
        self._images2 = images2
        self._labels = labels
        self._epochs_completed = 0
        self._index_in_epoch = 0

    @property
    def images1(self):
        return self._images1

    @property
    def images2(self):
        return self._images2

    @property
    def labels(self):
        return self._labels

    @property
    def num_examples(self):
        return self._num_examples

    @property
    def epochs_completed(self):
        return self._epochs_completed

    def next_batch(self, batch_size, fake_data=False):
        """Return the next `batch_size` examples from this data set."""
        if fake_data:
            fake_image = [1] * 784
            if self.one_hot:
                fake_label = [1] + [0] * 9
            else:
                fake_label = 0
            return [fake_image for _ in range(batch_size)], [fake_image for _ in range(batch_size)], \
                   [fake_label for _ in range(batch_size)]

        start = self._index_in_epoch
        self._index_in_epoch += batch_size
        if self._index_in_epoch > self._num_examples:
            # Finished epoch
            self._epochs_completed += 1
            # Shuffle the data
            perm = np.arange(self._num_examples)
            np.random.shuffle(perm)
            self._images1 = self._images1[perm]
            self._images2 = self._images2[perm]
            self._labels = self._labels[perm]
            # Start next epoch
            start = 0
            self._index_in_epoch = batch_size
            assert batch_size <= self._num_examples

        end = self._index_in_epoch
        return self._images1[start:end], self._images2[start:end], self._labels[start:end]
