from ml_collections import config_dict

def get_config():
    cfg = config_dict.ConfigDict()

    cfg.alg_name = 'gan'
    cfg.gen_type = 'mnist'
    cfg.dim = 784

    cfg.train_size = 60000
    cfg.test_size = 10000

    cfg.d_lr = 4e-4
    cfg.lr = 1e-4
    cfg.batch_size = 256 # 128
    cfg.eval_itvl = 300000
    cfg.max_step = 300000

    cfg.seed = 42

    return cfg
    # 0.5 / 0.2
    # 0.01 / 0.1