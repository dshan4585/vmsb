from ml_collections import config_dict

def get_config():
    cfg = config_dict.ConfigDict()

    cfg.alg_name = 'gan'
    cfg.dim = 784
    cfg.n_potential = 64
    cfg.eps = 1e-4
    cfg.S_init = 1e-4
    cfg.diagonal = True

    cfg.train_size = 60000
    cfg.test_size = 10000

    cfg.d_lr = 4e-4
    cfg.lr = 1e-4
    cfg.batch_size = 128 # 128
    cfg.eval_itvl = 100000
    cfg.max_step = 100000

    cfg.md = config_dict.ConfigDict()
    cfg.md.eta_start = 1.0
    cfg.md.eta_end = 0.01
    cfg.md.itvl = 100 # 200
    cfg.md.sample_size = 1 # 256

    cfg.burn_in = 0.0

    cfg.seed = 42

    return cfg
    # 0.5 / 0.2
    # 0.01 / 0.1