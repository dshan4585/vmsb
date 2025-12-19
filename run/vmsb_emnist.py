# Import
from datetime import datetime
start_time = datetime.now()

import os
import sys
import jax
import flax
import optax
import functools
import numpy as np
from tqdm import tqdm
import jax.numpy as jnp
import matplotlib.pyplot as plt
base_dir = os.path.split(os.path.dirname(__file__))[0]
src_dir = os.path.join(base_dir, 'src'); sys.path.append(src_dir)
data_dir = os.path.join(base_dir, 'data')
from lsb import Lsb, init_orthogonal_S, sb_opt, init_r_by_samples
from util import get_cfg, jax_random_key_with_settings, sample_array
from fn import vi0_simple
from torchmetrics.image.fid import FrechetInceptionDistance as _FID
import torch
import torchvision.utils as vutils
from typing import Any

# jax.config.update("jax_platform_name", "cpu")

# Parameter

cfg = get_cfg('cfg', f'{base_dir}/cfg/default_mnist.py')
key = jax_random_key_with_settings(cfg.seed)


# Data

x_train_np = np.load(os.path.join(data_dir, "mnist_image_train.npy")).reshape((-1, 784))
y_train_np = np.load(os.path.join(data_dir, "emnist_image_train.npy")).reshape((-1, 784))
x_test_np = np.load(os.path.join(data_dir, "mnist_image_test.npy")).reshape((-1, 784))
y_test_np = np.load(os.path.join(data_dir, "emnist_image_test.npy")).reshape((-1, 784))

x_train = jax.device_put(x_train_np)
y_train = jax.device_put(y_train_np)
x_test = jax.device_put(x_test_np)
y_test = jax.device_put(y_test_np)


# Model

sb = Lsb(cfg.dim, cfg.n_potential, cfg.eps, cfg.diagonal, cfg.S_init, jnp.float32)
key, subkey1, subkey2, subkey3, subkey4 = jax.random.split(key, 5)
vs = flax.core.FrozenDict(sb.init(subkey1, sample_array(x_train, cfg.batch_size, subkey2), key=subkey3))
vs = init_orthogonal_S(init_r_by_samples(vs, sample_array(y_train, cfg.n_potential, subkey4)))
opt = sb_opt(optax.adam(cfg.lr))
d_opt = optax.adam(cfg.d_lr, b1 = 0.5)

class MLP(flax.linen.Module):
    @flax.linen.compact
    def __call__(self, x):
        x = flax.linen.Dense(512)(x)
        x = flax.linen.swish(x)
        x = flax.linen.Dense(256)(x)
        x = flax.linen.swish(x)
        x = flax.linen.Dense(1)(x)
        return x

class CNN(flax.linen.Module):
    """A simple CNN model."""

    @flax.linen.compact
    def __call__(self, x, train):
        x = jnp.reshape(x, (-1, 28, 28, 1))
        x = flax.linen.Conv(features=64, kernel_size=(4, 4), strides=(2,2), padding=1)(x)
        x = flax.linen.leaky_relu(x, negative_slope=0.2) # , negative_slope=0.2
        # x = flax.linen.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
        x = flax.linen.Conv(features=128, kernel_size=(4, 4), strides=(2,2), padding=1)(x)
        x = flax.linen.BatchNorm(use_running_average=not train, momentum=0.9)(x)
        x = flax.linen.leaky_relu(x, negative_slope=0.2)
        # x = flax.linen.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
        x = x.reshape((x.shape[0], -1))  # flatten
        # x = flax.linen.Dense(features=512)(x)
        # x = flax.linen.leaky_relu(x, negative_slope=0.2)
        x = flax.linen.Dense(features=1024)(x)
        # x = flax.linen.BatchNorm(use_running_average=not train, momentum=0.8)(x)
        x = flax.linen.leaky_relu(x, negative_slope=0.2)
        x = flax.linen.Dense(features=1)(x)
        return x

from flax.training import train_state

class TrainState(train_state.TrainState):
    batch_stats: Any


# d = MLP()
d = CNN()
key, subkey1, subkey2 = jax.random.split(key, 3)
d_vs = flax.core.FrozenDict(d.init(subkey1, sample_array(x_train, cfg.batch_size, subkey2), train=False))
# d_st = d_opt.init(d_vs["params"])
d_params = d_vs['params']
d_batch_stats = d_vs['batch_stats']

d_st = TrainState.create(
  apply_fn=d.apply,
  params=d_params,
  batch_stats=d_batch_stats,
  tx=d_opt,
)

if "md" not in cfg.alg_name:
    st = opt.init(vs["params"])
else:
    vs_fast, vs_slow, vs_fast_capture = vs.copy(), vs.copy(), vs.copy()
    st = opt.init(flax.core.FrozenDict({"ps": vs["params"], "ps_fast": vs_fast["params"]}))

# Function

log_v = jax.jit(flax.linen.apply(lambda m, x: m.get_log_potential(x), sb))
log_c = jax.jit(flax.linen.apply(lambda m, x: m.get_log_C(x), sb))
model = jax.jit(flax.linen.apply(lambda m, x, k: m(x, k), sb))
model_gumbel = jax.jit(flax.linen.apply(lambda m, x, k: m.gumbel(x, k), sb))
drift = jax.jit(flax.linen.apply(lambda m, x, t: m.get_drift(x, t), sb))
sample_comp = functools.partial(jax.jit, static_argnums=2)(flax.linen.apply(lambda m, e, n, k: m.sample_comp(e, n, k), sb))
sample_comp_each = functools.partial(jax.jit, static_argnums=3)(flax.linen.apply(lambda m, e, x, n, k: m.sample_comp_each(e, x, n, k), sb))

disc = jax.jit(flax.linen.apply(lambda m, x, t: m(x, t), d))

def disc_loss(d_ps, d_st, vs, key):
    n = cfg.batch_size
    k1, k2, k3 = jax.random.split(key, 3)
    x = model(vs, sample_array(x_train, n, k1), k2)
    y = sample_array(y_train, n, k3)

    logits_x, updates = d_st.apply_fn(
        {'params': d_ps, 'batch_stats': d_st.batch_stats},
        x=x, train=True, mutable=['batch_stats'])

    logits_y, _ = d_st.apply_fn(
        {'params': d_ps, 'batch_stats': d_st.batch_stats},
        x=y, train=True, mutable=['batch_stats'])

    return -(
        jnp.mean(jax.nn.log_sigmoid(-logits_x)) + \
        jnp.mean(jax.nn.log_sigmoid(logits_y))), flax.core.FrozenDict(updates)

def gen_loss(vs, d_st, key):
    n = cfg.batch_size
    k1, k2 = jax.random.split(key, 2)
    x = sample_array(x_train, n, k1)

    logits = d_st.apply_fn(
        {'params': d_st.params, 'batch_stats': d_st.batch_stats},
        x=model_gumbel(vs, x, k2), train=False)

    return -jnp.mean(logits)

def md0_loss(eta, vs, vs_fast, vs_slow, key):
    key1, key2 = jax.random.split(key, 2)
    ys1 = jax.lax.stop_gradient(sample_comp(vs, cfg.eps, cfg.md.sample_size, key1))
    ys2 = jax.lax.stop_gradient(sample_comp(vs, cfg.eps, cfg.md.sample_size, key2))

    return \
        (1 - eta) * (vi0_simple(cfg.diagonal, cfg.eps, vs, (vs_slow), ys1)) + \
        (  eta  ) * (vi0_simple(cfg.diagonal, cfg.eps, vs, (vs_fast), ys2))

exp_name = f"{cfg.alg_name}_emnist_n_{cfg.n_potential}_eps_{cfg.eps}_lr_{cfg.lr}_seed_{cfg.seed}"
fig_path = f'{base_dir}/fig/{exp_name}'
if not os.path.exists(fig_path): os.makedirs(fig_path)

@functools.partial(jax.jit, static_argnums=4)
def train_gan(st, d_st, vs, key, update_fn):
    key, subkey, subkey2 = jax.random.split(key, 3)

    def gen_loss_fn(ps):
        return gen_loss({**vs, 'params': ps}, d_st, subkey)
    def disc_loss_fn(d_ps):
        return disc_loss(d_ps, d_st, vs, subkey2)

    _, ps = vs.pop('params')
    d_ps = d_st.params
    loss, grads = jax.value_and_grad(gen_loss_fn)(ps)
    (_, d_updates), d_grads = jax.value_and_grad(disc_loss_fn, has_aux=True)(d_ps)
    us, st_new = update_fn(grads, st, ps)
    ps_new = optax.apply_updates(ps, us)
    d_st_new = d_st.apply_gradients(grads=d_grads)
    d_st_new = d_st_new.replace(batch_stats=d_updates['batch_stats'])

    vs_new = flax.core.FrozenDict({**vs, "params": ps_new})
    # d_vs_new = flax.core.FrozenDict({**vs, "params": d_ps_new})
    return st_new, d_st_new, vs_new, loss, key

@functools.partial(jax.jit, static_argnums=8)
def train_md0_gan_pre(step, st, d_st, vs, vs_fast, vs_slow, vs_fast_capture, key, update_fn):
    key, subkey, subkey2 = jax.random.split(key, 3)
    eta = 1/(1/cfg.md.eta_start+
        (((step-1)//cfg.md.itvl)/(cfg.max_step//cfg.md.itvl-1))*
        (1/cfg.md.eta_end-1/cfg.md.eta_start))

    def loss_fast_fn(ps_fast):
        return gen_loss({**vs, 'params': ps_fast}, d_st, subkey)

    def disc_loss_fn(d_ps):
        return disc_loss(d_ps, d_st, vs_fast, subkey2)
    _, ps = vs.pop('params')
    _, ps_fast = vs_fast.pop('params')
    d_ps = d_st.params

    loss_fast, grads_fast = jax.value_and_grad(loss_fast_fn)(ps_fast)
    grads = flax.core.FrozenDict({"ps": jax.tree_util.tree_map(lambda p: jnp.zeros_like(p), ps), "ps_fast": grads_fast})

    ps_all = flax.core.FrozenDict({"ps": ps, "ps_fast": ps_fast})

    us, st_new = update_fn(grads, st, ps_all)
    ps_new = optax.apply_updates(ps_all, us)
    (_, d_updates), d_grads = jax.value_and_grad(disc_loss_fn, has_aux=True)(d_ps)

    d_st_new = d_st.apply_gradients(grads=d_grads)
    d_st_new = d_st_new.replace(batch_stats=d_updates['batch_stats'])

    vs_new = flax.core.FrozenDict({**vs, "params": ps_new["ps"]})
    vs_fast_new = flax.core.FrozenDict({**vs_fast, "params": ps_new["ps_fast"]})
    vs_slow_new = \
        jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_new, lambda: vs_slow)
    vs_fast_capture_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_fast_new, lambda: vs_fast_capture)

    return st_new, d_st_new, vs_new, vs_fast_new, vs_slow_new, vs_fast_capture_new, loss_fast, key

@functools.partial(jax.jit, static_argnums=8)
def train_md0_gan(step, st, d_st, vs, vs_fast, vs_slow, vs_fast_capture,
                  key, update_fn):
    key, subkey, subkey2, subkey3 = jax.random.split(key, 4)
    eta = 1/(1/cfg.md.eta_start+
        (((step-1)//cfg.md.itvl)/(cfg.max_step//cfg.md.itvl-1))*
        (1/cfg.md.eta_end-1/cfg.md.eta_start))

    def loss_fn(ps):
        return md0_loss(eta,
            {**vs, 'params': ps}, vs_fast_capture, vs_slow, subkey)

    def loss_fast_fn(ps_fast):
        return gen_loss({**vs, 'params': ps_fast}, d_st, subkey2)

    def disc_loss_fn(d_ps):
        return disc_loss(d_ps, d_st, vs_fast, subkey3)

    _, ps = vs.pop('params')
    _, ps_fast = vs_fast.pop('params')
    d_ps = d_st.params

    loss, grads = jax.value_and_grad(loss_fn)(ps)
    loss_fast, grads_fast = jax.value_and_grad(loss_fast_fn)(ps_fast)

    ps = flax.core.FrozenDict({"ps": ps, "ps_fast": ps_fast})
    grads = flax.core.FrozenDict({"ps": grads, "ps_fast": grads_fast})

    us, st_new = update_fn(grads, st, ps)

    ps_new = optax.apply_updates(ps, us)
    (_, d_updates), d_grads = jax.value_and_grad(disc_loss_fn, has_aux=True)(d_ps)

    d_st_new = d_st.apply_gradients(grads=d_grads)
    d_st_new = d_st_new.replace(batch_stats=d_updates['batch_stats'])

    vs_new = flax.core.FrozenDict({**vs, "params": ps_new["ps"]})
    vs_fast_new = flax.core.FrozenDict({**vs_fast, "params": ps_new["ps_fast"]})
    vs_slow_new = \
        jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_new, lambda: vs_slow)
    vs_fast_capture_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_fast_new, lambda: vs_fast_capture)
    return st_new, d_st_new, vs_new, vs_fast_new, vs_slow_new, vs_fast_capture_new, loss + loss_fast, key

def normalize(x):
    return jnp.clip(x / 2 + 0.5, 0, 1)

def unnormalize(x):
    return jnp.clip((x - 0.5) * 2, -1, 1)

@jax.jit
def to_uint8(x):
    return jnp.clip(255 * normalize(x) + 0.5, 0, 255).astype(jnp.uint8)

@jax.jit
def from_uint8(x):
    normlized = x.astype(jnp.float32) / 255
    return unnormalize(normlized)

@jax.jit
def to_int8_rgb(v):
    x = jnp.reshape(v, (-1, 28, 28))
    return jnp.tile(jnp.reshape(jnp.clip(255 * normalize(x) + 0.5, 0, 255).astype(jnp.uint8), (-1, 1, 28, 28)), (1, 3, 1, 1))

fid = _FID()
target = torch.from_numpy(np.array(to_int8_rgb(y_test)))
fid.update(target, real=True)

eval_steps = []
eval_scores = []

def compute_fid(tensor):
    fid.update(tensor, real=False)
    return fid.compute().item()

def evaluate(step, key):
    preds_list = []
    num = 100
    for _ in range(y_test.shape[0] // num):
        key, subkey1, subkey2 = jax.random.split(key, 3)
        xs = sample_array(x_train, num, subkey1)
        preds = model(vs, xs, subkey2)
        preds_list.append(np.array(to_int8_rgb(preds)))

    eval_steps.append(step)
    eval_scores.append(compute_fid(torch.from_numpy(np.concatenate(preds_list))))
    return key

def compute_fid_train(key):
    preds_list = []
    num = 100
    for _ in range(y_test.shape[0] // num):
        key, subkey1, subkey2 = jax.random.split(key, 3)
        xs = sample_array(x_train, num, subkey1)
        preds = model(vs, xs, subkey2)
        preds_list.append(np.array(to_int8_rgb(preds)))

    return compute_fid(torch.from_numpy(np.concatenate(preds_list))), key

def compute_fid_test(key):
    preds_list = []
    num = 100
    for _ in range(y_test.shape[0] // num):
        key, subkey1, subkey2 = jax.random.split(key, 3)
        xs = sample_array(x_test, num, subkey1)
        preds = model(vs, xs, subkey2)
        preds_list.append(np.array(to_int8_rgb(preds)))

    return compute_fid(torch.from_numpy(np.concatenate(preds_list))), key

# progress_bar, key = tqdm(range(1, cfg.max_step + 1)), evaluate(0, key)

if cfg.alg_name == 'gan':
    progress_bar = tqdm(range(1, cfg.max_step + 1))

    for step in progress_bar:
        st, d_st, vs, loss, key = train_gan(st, d_st, vs, key, opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')
        if step % cfg.eval_itvl == 0: key = evaluate(step, key)

elif cfg.alg_name == 'md0_gan':

    if cfg.burn_in > 0.0:
        progress_bar2 = tqdm(range(1, int(cfg.max_step * cfg.burn_in) + 1))
        for step in progress_bar2:
            st, d_st, vs, vs_fast, vs_slow, vs_fast_capture, loss, key = \
                train_md0_gan_pre(step, st, d_st, vs, vs_fast, vs_slow, vs_fast_capture, key, opt.update)
            progress_bar2.set_description(f'loss [{loss: >13.5f}]')
        vs, vs_slow = vs_fast.copy(), vs_fast.copy()

    progress_bar = tqdm(range(1, cfg.max_step + 1))

    for step in progress_bar:
        st, d_st, vs, vs_fast, vs_slow, vs_fast_capture, loss, key = \
            train_md0_gan(step, st, d_st, vs, vs_fast, vs_slow, vs_fast_capture, key, opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')
        if step % cfg.eval_itvl == 0: key = evaluate(step, key)

else: raise ValueError("Invalid algorithm name")

end_time = datetime.now()

for i in range(10):
    key, subkey1, subkey2 = jax.random.split(key, 3)
    y_eval = jnp.reshape(normalize(model(vs, sample_array(x_train, 100, subkey1), subkey2)), (-1, 1, 28, 28))
    vutils.save_image(torch.from_numpy(np.array(y_eval)),
        os.path.join(fig_path, f'result_{i}.png'), nrow=10)

print(f"FID: {eval_scores}")
fid_train, key = compute_fid_train(key)
fid_test, key = compute_fid_test(key)

print(f"FID (train): {fid_train}")
print(f"FID (test): {fid_test}")
print(f"Elapsed: {end_time - start_time}")


import pickle

with open(os.path.join(fig_path, 'scores.pkl'), "wb") as fp:
    pickle.dump(eval_scores, fp)


import pickle

def paramsave(path: str, vs):
    ckpt = jax.tree_util.tree_map(lambda leaf: np.array(leaf), vs["params"]).unfreeze()

    with open(os.path.join(path, 'param.pkl'), 'wb') as file:
        pickle.dump(ckpt, file)

def paramload(path):
    with open(os.path.join(path, 'param.pkl'), 'rb') as file:
        ckpt = pickle.load(file)
    return ckpt

paramsave(fig_path, vs)


from sklearn.metrics import mean_squared_error
def evaluate_msd(n, key):
    inputs_list = []
    preds_list = []
    num = 100
    for _ in range(n // num):
        key, subkey1, subkey2 = jax.random.split(key, 3)
        xs = sample_array(x_train, num, subkey1)
        preds = model(vs, xs, subkey2)
        inputs_list.append(np.array(normalize(xs), dtype=np.float64))
        preds_list.append(np.array(normalize(preds), dtype=np.float64))
    return mean_squared_error(np.concatenate(inputs_list), np.concatenate(preds_list))

key, subkey = jax.random.split(key)
msd = evaluate_msd(10000, subkey)
print(f"MSD: {evaluate_msd(10000, subkey)}")

with open(os.path.join(fig_path, 'msd.pkl'), "wb") as fp:
    pickle.dump(msd, fp)

