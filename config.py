
data_dict = {
    0: 'Scene_15',
    1: 'LandUse_21',
    3: 'BDGP',
    4:'cub_googlenet_doc2vec_c10'

}

def get_config(flag=1):
    data_name = data_dict[flag]
    if data_name in ['Scene_15']:
        return dict(
            dataset=data_name,
            topk=10,
            missing_rate=0.0,
            n_clusters=15,
            seed=42,
            latent_dim=512,
            in_dims=[59, 20],
            gcn_hidden_dims=[1024, 1024, 1024],
            print_num=50,
            training=dict(
                lr=1.0e-3,
                epoch=500,
                batch_size=128,
                lambda_rec=0.1,
                lambda_mmi=1.0,
                lambda_mmd=1.0,
                lambda_kl_dec=1.0,
                lambda_kl_hc=0.1,
                hc_warmup_epoch=100,
                use_cluster_update=True,
                ema_momentum=0.9,
                temperature=0.5,
            ),
            Autoencoder=dict(
                gcnEncoder1=[59, 1024, 1024, 1024, 512],
                gcnEncoder2=[20, 1024, 1024, 1024, 512],
                activations1='relu',
                activations2='relu',
                batchnorm=True,
            )
        )
    elif data_name in ['LandUse_21']:
        return dict(
            dataset=data_name,
            topk=10,
            missing_rate=0.0,
            n_clusters=21,
            seed=42,
            latent_dim=256,
            in_dims=[59, 20],
            gcn_hidden_dims=[1024, 1024, 1024],
            print_num=10,
            training=dict(
                lr=1.0e-3,
                epoch=500,
                batch_size=256,
                lambda_rec=0.1,
                lambda_mmi=5.0,
                lambda_mmd=1.0,
                lambda_kl_dec=1.0,
                lambda_kl_hc=0.1,
                hc_warmup_epoch=100,
                use_cluster_update=True,
                ema_momentum=0.9,
                temperature=0.5,
            ),
            Autoencoder=dict(
                gcnEncoder1=[59, 1024, 1024, 1024, 256],
                gcnEncoder2=[20, 1024, 1024, 1024, 256],
                activations1='relu',
                activations2='relu',
                batchnorm=True,
            ),
        )

    elif data_name in ['BDGP']:
        return dict(
            dataset=data_name,
            topk=10,
            missing_rate=0.0,
            n_clusters=5,
            seed=42,
            latent_dim=128,
            in_dims=[1750,79],
            gcn_hidden_dims=[1024, 1024, 1024],
            print_num=10,
            training=dict(
                lr=1.0e-3,
                epoch=500,
                batch_size=256,
                lambda_rec=0.1,
                lambda_mmi=1.0,
                lambda_mmd=1.0,
                lambda_kl_dec=1.0,
                lambda_kl_hc=0.1,
                hc_warmup_epoch=100,
                use_cluster_update=True,
                ema_momentum=0.9,
                temperature=0.5,
            ),
            Autoencoder=dict(
                gcnEncoder1=[1750, 1024, 1024, 1024, 512],
                gcnEncoder2=[79, 1024, 1024, 1024, 512],
                activations1='relu',
                activations2='relu',
                batchnorm=True,
            ),
        )

    elif data_name in ['cub_googlenet_doc2vec_c10']:
        return dict(
            dataset=data_name,
            topk=10,
            missing_rate=0.0,  # 这里按你实验需要改成 0.1/0.3/0.5/0.7
            n_clusters=10,  # K = 10
            seed=42,
            latent_dim=256,
            in_dims=[1024, 300],  # 两个视图的特征维度
            gcn_hidden_dims=[1024, 1024, 1024],
            print_num=10,
            training=dict(
                lr=1.0e-3,
                epoch=500,
                batch_size=256,  # CUB N=600，其实可以用 128 或 256；256也能跑
                lambda_rec=0.1,
                lambda_mmi=5.0,
                lambda_mmd=1.0,
                lambda_kl_dec=1.0,
                lambda_kl_hc=0.1,
                hc_warmup_epoch=100,
                use_cluster_update=True,
                ema_momentum=0.9,
                temperature=0.5,
            ),
            Autoencoder=dict(
                gcnEncoder1=[1024, 1024, 1024, 1024, 256],  # 输入维度换成 1024
                gcnEncoder2=[300, 1024, 1024, 1024, 256],  # 输入维度换成 300
                activations1='relu',
                activations2='relu',
                batchnorm=True,
            ),
        )
