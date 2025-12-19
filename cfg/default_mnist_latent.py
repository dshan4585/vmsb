from ml_collections import config_dict

def get_config():
    cfg = config_dict.ConfigDict()

    cfg.alg_name = 'lsb'
    cfg.dim = 128
    cfg.n_potential = 256
    cfg.eps = 1e-4
    cfg.S_init = 0.1
    cfg.diagonal = True

    cfg.train_size = 60000
    cfg.test_size = 10000

    cfg.lr = 3e-4
    cfg.batch_size = 128
    cfg.max_step = 30000

    cfg.md = config_dict.ConfigDict()
    cfg.md.eta_start = 1.0
    cfg.md.eta_end = 0.01
    cfg.md.itvl = 80 # 200
    cfg.md.sample_size = 10 # 256

    cfg.burn_in = 0.0

    cfg.seed = 42

    return cfg

# python3 run/vmsb_mnist_latent.py --cfg.alg_name lsbm --cfg.n_potential 1024 --cfg.eps 1e-4 --cfg.batch_size 256 --cfg.max_step 100000