import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import random
import sys
import numpy as np
import torch
from statistics import mean, stdev

# Project root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.datasets import load_data
from utils.graph_adjacency import get_observed_adjacency
from utils.get_indicator_matrix_A import get_mask
from config import get_config
from models.GCMIDA import GCMIDA, kmeans_init_cluster, run_train


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 修改这里切换数据集。
    flag = 0

    for missing_rate in [0.1, 0.3, 0.5, 0.7]:
        print(f"\n-------------------- Missing rate = {missing_rate} --------------------")
        acc_all, nmi_all, ari_all = [], [], []

        for run in range(5):
            config = get_config(flag=flag)
            run_seed = int(config.get('seed', 42)) + run
            set_seed(run_seed)

            print(f"Run {run + 1}/5 | Seed: {run_seed}")

            config['missing_rate'] = missing_rate
            config['print_num'] = 50

            # 保持原训练逻辑：只在 config 没有这些键时补默认值，不覆盖已有配置。
            config['training'].setdefault('lambda_kl_dec', 1.0)
            config['training'].setdefault('lambda_kl_hc', 0.5)

            print(f"Loading dataset: {config['dataset']}")
            X_list, Y_list = load_data(config)
            view_num = len(X_list)
            data_len = X_list[0].shape[0]

            if view_num != 2:
                raise NotImplementedError("This training script currently follows your paper's two-view setting.")

            # Generate indicator matrix M: 1=observed, 0=missing.
            mask_np = get_mask(view_num, data_len, missing_rate).astype(np.int32)

            # Tensorize original features.
            X_raw = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in X_list]
            Y = torch.as_tensor(Y_list[0], dtype=torch.long, device=device)
            mask = torch.as_tensor(mask_np, dtype=torch.int32, device=device)

            # Imputation-free input: missing views are zeroed, but never used as reconstruction/MMI/MMD targets.
            X_masked = [
                X_raw[v] * mask[:, v].float().unsqueeze(1)
                for v in range(view_num)
            ]

            # Paper-aligned graph: KNN search is restricted to observed samples Omega_v.
            adj_list = [
                get_observed_adjacency(X_raw[v], mask[:, v], topk=config['topk'])[0]
                for v in range(view_num)
            ]

            model = GCMIDA(config).to(device)
            config['mask'] = mask

            data = {
                'X': X_masked,
                'X_raw': X_raw,
                'Y': Y,
                'A': adj_list,
                'mask': mask,
            }

            kmeans_init_cluster(
                model,
                X_masked[0], X_masked[1],
                adj_list[0].to(device), adj_list[1].to(device),
                mask,
                device,
                config['n_clusters']
            )

            acc, nmi, ari = run_train(model, data, config, device)

            acc_all.append(acc)
            nmi_all.append(nmi)
            ari_all.append(ari)

            print(f"Run result | ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}")
            print("------------------------ One run over ------------------------")

        print(f"ACC: {acc_all}")
        print(f"NMI: {nmi_all}")
        print(f"ARI: {ari_all}")
        print("ACC {:.3f} std {:.3f} NMI {:.3f} std {:.3f} ARI {:.3f} std {:.3f}".format(
            mean(acc_all), stdev(acc_all),
            mean(nmi_all), stdev(nmi_all),
            mean(ari_all), stdev(ari_all)
        ))


if __name__ == '__main__':
    main()