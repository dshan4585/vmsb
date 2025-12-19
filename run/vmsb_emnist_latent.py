# Import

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
from fn import vi0, vi0_simple
from torchmetrics.image.fid import FrechetInceptionDistance as _FID
import torch
import torchvision.utils as vutils
from typing import Any
import pickle

# jax.config.update("jax_platform_name", "cpu")

# Parameter

cfg = get_cfg('cfg', f'{base_dir}/cfg/default_mnist_latent.py')
key = jax_random_key_with_settings(cfg.seed)


# Data

alae_data_path = f'{base_dir}/data/all_alae'
alae_fig_path = f'{base_dir}/fig/all_alae'


from flax import linen as nn

class Generator(nn.Module):
    features: int = 64
    dtype: type = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True):
        conv_transpose = functools.partial(nn.ConvTranspose, padding='VALID', dtype=self.dtype)
        batch_norm = functools.partial(nn.BatchNorm, use_running_average=not train, axis=-1, dtype=self.dtype)

        x = x.reshape((-1, 1, 1, 128))
        x = conv_transpose(self.features*8, kernel_size=[3, 3], strides=[2, 2])(x)
        x = batch_norm()(x)
        x = nn.relu(x)
        x = conv_transpose(self.features*4, kernel_size=[4, 4], strides=[1, 1])(x)
        x = batch_norm()(x)
        x = nn.relu(x)
        x = conv_transpose(self.features*2, kernel_size=[3, 3], strides=[2, 2])(x)
        x = batch_norm()(x)
        x = nn.relu(x)
        x = conv_transpose(1, [4, 4], [2, 2])(x)
        x = jnp.tanh(x)
        return x

class Encoder(nn.Module):
    @nn.compact
    def __call__(self, x, train):
        x = nn.Conv(features=64, kernel_size=(4, 4), strides=(2,2), padding=1)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = nn.Conv(features=128, kernel_size=(4, 4), strides=(2,2), padding=1)(x)
        x = nn.BatchNorm(use_running_average=not train, momentum=0.9)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(features=1024)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = nn.Dense(features=128, use_bias=False)(x)
        return x

g = Generator()
e = Encoder()

def paramload(path):
    with open(os.path.join(path, 'g_param.pkl'), 'rb') as file:
        g_ckpt = pickle.load(file)
    with open(os.path.join(path, 'e_param.pkl'), 'rb') as file:
        e_ckpt = pickle.load(file)
    return flax.core.FrozenDict(jax.tree_util.tree_map(lambda leaf: np.array(leaf), g_ckpt)), flax.core.FrozenDict(jax.tree_util.tree_map(lambda leaf: np.array(leaf), e_ckpt))

g_vs, e_vs = paramload(alae_data_path)


enc = jax.jit(flax.linen.apply(lambda e, x: e(x, False), e))
dec = jax.jit(flax.linen.apply(lambda g, z: g(z, False), g))

x_train_np = np.load(os.path.join(data_dir, "mnist_image_train.npy")).reshape((-1, 28, 28, 1))
y_train_np = np.load(os.path.join(data_dir, "emnist_image_train.npy")).reshape((-1, 28, 28, 1))
x_test_np = np.load(os.path.join(data_dir, "mnist_image_test.npy")).reshape((-1, 28, 28, 1))
y_test_np = np.load(os.path.join(data_dir, "emnist_image_test.npy")).reshape((-1, 28, 28, 1))

x_train_im = jax.device_put(x_train_np)
y_train_im = jax.device_put(y_train_np)
x_test_im = jax.device_put(x_test_np)
y_test_im = jax.device_put(y_test_np)

x_train = enc(e_vs, x_train_im)
y_train = enc(e_vs, y_train_im)
x_test = enc(e_vs, x_test_im)
y_test = enc(e_vs, y_test_im)

# Model

sb = Lsb(cfg.dim, cfg.n_potential, cfg.eps, cfg.diagonal, cfg.S_init, jnp.float32)
key, subkey1, subkey2, subkey3, subkey4 = jax.random.split(key, 5)
vs = flax.core.FrozenDict(sb.init(subkey1, sample_array(x_train, cfg.batch_size, subkey2), key=subkey3))
vs = init_orthogonal_S(init_r_by_samples(vs, sample_array(y_train, cfg.n_potential, subkey4)))
opt = sb_opt(optax.adam(cfg.lr))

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

def lsb_loss(vs, key):
    n = cfg.batch_size
    k1, k2 = jax.random.split(key)
    x = sample_array(x_train, n, k1)
    y = sample_array(y_train, n, k2)
    return jnp.mean(log_c(vs, x)) - jnp.mean(log_v(vs, y))

def lsbm_loss(vs, key):
    n = cfg.batch_size
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = sample_array(x_train, n, k1)
    y = sample_array(y_train, n, k2)
    t = 0.99 * jax.random.uniform(k3, (x.shape[0], 1))
    x_t = y * t + x * (1 - t) + \
        jax.lax.sqrt(cfg.eps * t * (1 - t)) * \
        jax.random.normal(k4, x.shape)
    drift_target = (y - x_t) / (1 - t)
    diff = drift_target - drift(vs, x_t, jnp.reshape(t, -1))
    return 0.5 * jnp.mean(jax.vmap(jnp.inner)(diff, diff))

def md0_loss(eta, vs, vs_fast, vs_slow, key):
    key1, key2 = jax.random.split(key, 2)
    ys1 = jax.lax.stop_gradient(sample_comp(vs, cfg.eps, cfg.md.sample_size, key1))
    ys2 = jax.lax.stop_gradient(sample_comp(vs, cfg.eps, cfg.md.sample_size, key2))

    return \
        (1 - eta) * (vi0(cfg.diagonal, cfg.eps, vs, (vs_slow), ys1)) + \
        (  eta  ) * (vi0(cfg.diagonal, cfg.eps, vs, (vs_fast), ys2))

def md0_simple_loss(eta, vs, vs_fast, vs_slow, key):
    key1, key2 = jax.random.split(key, 2)
    ys1 = jax.lax.stop_gradient(sample_comp(vs, cfg.eps, cfg.md.sample_size, key1))
    ys2 = jax.lax.stop_gradient(sample_comp(vs, cfg.eps, cfg.md.sample_size, key2))

    return \
        (1 - eta) * (vi0_simple(cfg.diagonal, cfg.eps, vs, (vs_slow), ys1)) + \
        (  eta  ) * (vi0_simple(cfg.diagonal, cfg.eps, vs, (vs_fast), ys2))

def md_loss(eta, vs, vs_fast, vs_slow, key):
    n = cfg.batch_size
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = sample_array(x_train, n, k1)
    ys1 = jax.lax.stop_gradient(sample_comp_each(vs, cfg.eps, x, cfg.md.sample_size, k2))
    ys2 = jax.lax.stop_gradient(sample_comp_each(vs, cfg.eps, x, cfg.md.sample_size, k3))
    return \
        (1 - eta) * jnp.mean(vi(cfg.diagonal, cfg.eps, vs, (vs_slow), x, ys1)) + \
        (  eta  ) * jnp.mean(vi(cfg.diagonal, cfg.eps, vs, (vs_fast), x, ys2))

# train

exp_name = f"{cfg.alg_name}_emnist_latent_n_{cfg.n_potential}_eps_{cfg.eps}_{cfg.seed}"
fig_path = f'{base_dir}/fig/{exp_name}'
if not os.path.exists(fig_path): os.makedirs(fig_path)

print(exp_name)

@functools.partial(jax.jit, static_argnums=3)
def train_lsb(st, vs, key, update_fn):
    key, subkey = jax.random.split(key)
    def loss_fn(ps):
        return lsb_loss({**vs, 'params': ps}, subkey)
    _, ps = vs.pop('params')
    loss, grads = jax.value_and_grad(loss_fn)(ps)
    us, st_new = update_fn(grads, st, ps)
    ps_new = optax.apply_updates(ps, us)
    vs_new = flax.core.FrozenDict({**vs, "params": ps_new})
    return st_new, vs_new, loss, key

@functools.partial(jax.jit, static_argnums=3)
def train_lsbm(st, vs, key, update_fn):
    key, subkey = jax.random.split(key)
    def loss_fn(ps):
        return lsbm_loss({**vs, 'params': ps}, subkey)
    _, ps = vs.pop('params')
    loss, grads = jax.value_and_grad(loss_fn)(ps)
    us, st_new = update_fn(grads, st, ps)
    ps_new = optax.apply_updates(ps, us)
    vs_new = flax.core.FrozenDict({**vs, "params": ps_new})
    return st_new, vs_new, loss, key


@functools.partial(jax.jit, static_argnums=7)
def train_md0_pre(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, update_fn):
    key, subkey, subkey2 = jax.random.split(key, 3)
    eta = 1/(1/cfg.md.eta_start+
        (((step-1)//cfg.md.itvl)/(cfg.max_step//cfg.md.itvl-1))*
        (1/cfg.md.eta_end-1/cfg.md.eta_start))

    def loss_fast_fn(ps_fast):
        return lsb_loss({**vs, 'params': ps_fast}, subkey2)

    _, ps = vs.pop('params')
    _, ps_fast = vs_fast.pop('params')

    loss_fast, grads_fast = jax.value_and_grad(loss_fast_fn)(ps_fast)

    grads = flax.core.FrozenDict({"ps": jax.tree_util.tree_map(lambda p: jnp.zeros_like(p), ps), "ps_fast": grads_fast})
    ps_all = flax.core.FrozenDict({"ps": ps, "ps_fast": ps_fast})
    us, st_new = update_fn(grads, st, ps_all)
    ps_new = optax.apply_updates(ps_all, us)
    vs_new = flax.core.FrozenDict({**vs, "params": ps_new["ps"]})
    vs_fast_new = flax.core.FrozenDict({**vs_fast, "params": ps_new["ps_fast"]})
    vs_slow_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_new, lambda: vs_slow)
    vs_fast_capture_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_fast_new, lambda: vs_fast_capture)
    return st_new, vs_new, vs_fast_new, vs_slow_new, vs_fast_capture_new, loss_fast, key

@functools.partial(jax.jit, static_argnums=7)
def train_md0_lsbm_pre(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, update_fn):
    key, subkey, subkey2 = jax.random.split(key, 3)
    eta = 1/(1/cfg.md.eta_start+
        (((step-1)//cfg.md.itvl)/(cfg.max_step//cfg.md.itvl-1))*
        (1/cfg.md.eta_end-1/cfg.md.eta_start))

    def loss_fast_fn(ps_fast):
        return lsbm_loss({**vs, 'params': ps_fast}, subkey2)

    _, ps = vs.pop('params')
    _, ps_fast = vs_fast.pop('params')

    loss_fast, grads_fast = jax.value_and_grad(loss_fast_fn)(ps_fast)

    grads = flax.core.FrozenDict({"ps": jax.tree_util.tree_map(lambda p: jnp.zeros_like(p), ps), "ps_fast": grads_fast})
    ps_all = flax.core.FrozenDict({"ps": ps, "ps_fast": ps_fast})
    us, st_new = update_fn(grads, st, ps_all)
    ps_new = optax.apply_updates(ps_all, us)
    vs_new = flax.core.FrozenDict({**vs, "params": ps_new["ps"]})

    vs_fast_new = flax.core.FrozenDict({**vs_fast, "params": ps_new["ps_fast"]})
    vs_slow_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_new, lambda: vs_slow)
    vs_fast_capture_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_fast_new, lambda: vs_fast_capture)
    return st_new, vs_new, vs_fast_new, vs_slow_new, vs_fast_capture_new, loss_fast, key


@functools.partial(jax.jit, static_argnums=7)
def train_md0(step, st, vs, vs_fast, vs_fast_capture, vs_slow, key, update_fn):
    key, subkey, subkey2 = jax.random.split(key, 3)
    eta = 1/(1/cfg.md.eta_start+
        (((step-1)//cfg.md.itvl)/(cfg.max_step//cfg.md.itvl-1))*
        (1/cfg.md.eta_end-1/cfg.md.eta_start))

    def loss_fn(ps):
        return md0_loss(eta,
            {**vs, 'params': ps}, vs_fast_capture, vs_slow, subkey)

    def loss_simple_fn(ps):
        return md0_simple_loss(eta,
            {**vs, 'params': ps}, vs_fast_capture, vs_slow, subkey)

    def loss_fast_fn(ps_fast):
        return lsb_loss({**vs, 'params': ps_fast}, subkey2)

    _, ps = vs.pop('params')
    _, ps_fast = vs_fast.pop('params')

    if cfg.n_potential < 512:
        loss, grads = jax.value_and_grad(loss_fn)(ps)
    else:
        loss, grads = jax.value_and_grad(loss_simple_fn)(ps)
    loss_fast, grads_fast = jax.value_and_grad(loss_fast_fn)(ps_fast)

    ps = flax.core.FrozenDict({"ps": ps, "ps_fast": ps_fast})
    grads = flax.core.FrozenDict({"ps": grads, "ps_fast": grads_fast})

    us, st_new = update_fn(grads, st, ps)
    ps_new = optax.apply_updates(ps, us)
    vs_new = flax.core.FrozenDict({**vs, "params": ps_new["ps"]})
    vs_fast_new = flax.core.FrozenDict({**vs_fast, "params": ps_new["ps_fast"]})
    vs_slow_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_new, lambda: vs_slow)
    vs_fast_capture_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_fast_new, lambda: vs_fast_capture)
    return st_new, vs_new, vs_fast_new, vs_slow_new, vs_fast_capture_new, loss + loss_fast, key

@functools.partial(jax.jit, static_argnums=7)
def train_md0_lsbm(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, update_fn):
    key, subkey, subkey2 = jax.random.split(key, 3)
    eta = 1/(1/cfg.md.eta_start+
        (((step-1)//cfg.md.itvl)/(cfg.max_step//cfg.md.itvl-1))*
        (1/cfg.md.eta_end-1/cfg.md.eta_start))

    def loss_fn(ps):
        return md0_loss(eta,
            {**vs, 'params': ps}, vs_fast_capture, vs_slow, subkey)

    def loss_simple_fn(ps):
        return md0_simple_loss(eta,
            {**vs, 'params': ps}, vs_fast_capture, vs_slow, subkey)

    def loss_fast_fn(ps_fast):
        return lsbm_loss({**vs, 'params': ps_fast}, subkey2)

    _, ps = vs.pop('params')
    _, ps_fast = vs_fast.pop('params')

    if cfg.n_potential < 512:
        loss, grads = jax.value_and_grad(loss_fn)(ps)
    else:
        loss, grads = jax.value_and_grad(loss_simple_fn)(ps)
    loss_fast, grads_fast = jax.value_and_grad(loss_fast_fn)(ps_fast)

    ps = flax.core.FrozenDict({"ps": ps, "ps_fast": ps_fast})
    grads = flax.core.FrozenDict({"ps": grads, "ps_fast": grads_fast})

    us, st_new = update_fn(grads, st, ps)
    ps_new = optax.apply_updates(ps, us)
    vs_new = flax.core.FrozenDict({**vs, "params": ps_new["ps"]})
    vs_fast_new = flax.core.FrozenDict({**vs_fast, "params": ps_new["ps_fast"]})
    vs_slow_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_new, lambda: vs_slow)
    vs_fast_capture_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_fast_new, lambda: vs_fast_capture)
    return st_new, vs_new, vs_fast_new, vs_slow_new, vs_fast_capture_new, loss + loss_fast, key

@functools.partial(jax.jit, static_argnums=7)
def train_md(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, update_fn):
    key, subkey, subkey2 = jax.random.split(key, 3)
    eta = 1/(1/cfg.md.eta_start+
        (((step-1)//cfg.md.itvl)/(cfg.max_step//cfg.md.itvl-1))*
        (1/cfg.md.eta_end-1/cfg.md.eta_start))

    def loss_fn(ps, key):
        return md_loss(eta,
            {**vs, 'params': ps}, vs_fast_capture, vs_slow, key)

    def loss_fast_fn(ps_fast):
        return lsb_loss({**vs, 'params': ps_fast}, subkey2)

    _, ps = vs.pop('params')
    _, ps_fast = vs_fast.pop('params')

    n = cfg.md.accumulation
    ks = jax.random.split(subkey, n)
    def body_fun(i, val):
        loss, grads = jax.value_and_grad(loss_fn)(ps, ks[i])
        return loss/n+val[0], jax.tree_util.tree_map(lambda x, y: x/n + y, grads, val[1])

    loss, grads = jax.lax.fori_loop(0, n, body_fun, (0.0, jax.tree_util.tree_map(jnp.zeros_like, ps)))
    loss_fast, grads_fast = jax.value_and_grad(loss_fast_fn)(ps_fast)

    ps = flax.core.FrozenDict({"ps": ps, "ps_fast": ps_fast})
    grads = flax.core.FrozenDict({"ps": grads, "ps_fast": grads_fast})

    us, st_new = update_fn(grads, st, ps)
    ps_new = optax.apply_updates(ps, us)
    vs_new = flax.core.FrozenDict({**vs, "params": ps_new["ps"]})
    vs_fast_new = flax.core.FrozenDict({**vs_fast, "params": ps_new["ps_fast"]})
    vs_slow_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_new, lambda: vs_slow)
    vs_fast_capture_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_fast_new, lambda: vs_fast_capture)
    return st_new, vs_new, vs_fast_new, vs_slow_new, vs_fast_capture_new, loss + loss_fast, key

@functools.partial(jax.jit, static_argnums=7)
def train_md_lsbm(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, update_fn):
    key, subkey, subkey2 = jax.random.split(key, 3)
    eta = 1/(1/cfg.md.eta_start+
        (((step-1)//cfg.md.itvl)/(cfg.max_step//cfg.md.itvl-1))*
        (1/cfg.md.eta_end-1/cfg.md.eta_start))

    def loss_fn(ps, key):
        return md_loss(eta,
            {**vs, 'params': ps}, vs_fast_capture, vs_slow, key)

    def loss_fast_fn(ps_fast):
        return lsbm_loss({**vs, 'params': ps_fast}, subkey2)

    _, ps = vs.pop('params')
    _, ps_fast = vs_fast.pop('params')

    n = cfg.md.accumulation
    ks = jax.random.split(subkey, n)
    def body_fun(i, val):
        loss, grads = jax.value_and_grad(loss_fn)(ps, ks[i])
        return loss/n+val[0], jax.tree_util.tree_map(lambda x, y: x/n + y, grads, val[1])

    loss, grads = jax.lax.fori_loop(0, n, body_fun, (0.0, jax.tree_util.tree_map(jnp.zeros_like, ps)))
    loss_fast, grads_fast = jax.value_and_grad(loss_fast_fn)(ps_fast)

    ps = flax.core.FrozenDict({"ps": ps, "ps_fast": ps_fast})
    grads = flax.core.FrozenDict({"ps": grads, "ps_fast": grads_fast})

    us, st_new = update_fn(grads, st, ps)
    ps_new = optax.apply_updates(ps, us)
    vs_new = flax.core.FrozenDict({**vs, "params": ps_new["ps"]})
    vs_fast_new = flax.core.FrozenDict({**vs_fast, "params": ps_new["ps_fast"]})
    vs_slow_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_new, lambda: vs_slow)
    vs_fast_capture_new = jax.lax.cond(step % cfg.md.itvl == 0, lambda: vs_fast_new, lambda: vs_fast_capture)
    return st_new, vs_new, vs_fast_new, vs_slow_new, vs_fast_capture_new, loss + loss_fast, key


if cfg.alg_name == 'lsb':

    progress_bar = tqdm(range(1, cfg.max_step + 1))
    for step in progress_bar:
        st, vs, loss, key = train_lsb(st, vs, key, opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')

elif cfg.alg_name == 'lsbm':

    progress_bar = tqdm(range(1, cfg.max_step + 1))
    for step in progress_bar:
        st, vs, loss, key = train_lsbm(st, vs, key, opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')

elif cfg.alg_name == 'md0':

    if cfg.burn_in > 0.0:
        progress_bar2 = tqdm(range(1, int(cfg.max_step * cfg.burn_in) + 1))
        for step in progress_bar2:
            st, vs, vs_fast, vs_slow, vs_fast_capture, loss, key = train_md0_pre(step,
                st, vs, vs_fast, vs_slow, vs_fast_capture, key, opt.update)
            progress_bar2.set_description(f'loss [{loss: >13.5f}]')
        vs, vs_slow = vs_fast.copy(), vs_fast.copy()

    progress_bar = tqdm(range(1, cfg.max_step + 1))
    for step in progress_bar:
        st, vs, vs_fast, vs_slow, vs_fast_capture, loss, key = \
            train_md0(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')

elif cfg.alg_name == 'md0_lsbm':

    if cfg.burn_in > 0.0:
        progress_bar2 = tqdm(range(1, int(cfg.max_step * cfg.burn_in) + 1))
        for step in progress_bar2:
            st, vs, vs_fast, vs_slow, vs_fast_capture, loss, key = train_md0_lsbm_pre(step,
                st, vs, vs_fast, vs_slow, vs_fast_capture, key, opt.update)
            progress_bar2.set_description(f'loss [{loss: >13.5f}]')
        vs, vs_slow = vs_fast.copy(), vs_fast.copy()

    progress_bar = tqdm(range(1, cfg.max_step + 1))
    for step in progress_bar:
        st, vs, vs_fast, vs_slow, vs_fast_capture, loss, key = \
            train_md0_lsbm(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')

elif cfg.alg_name == 'md':

    progress_bar = tqdm(range(1, cfg.max_step + 1))
    for step in progress_bar:
        st, vs, vs_fast, vs_slow, vs_fast_capture, loss, key = \
            train_md0(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')

elif cfg.alg_name == 'md_lsbm':

    progress_bar = tqdm(range(1, cfg.max_step + 1))
    for step in progress_bar:
        st, vs, vs_fast, vs_slow, vs_fast_capture, loss, key = \
            train_md_lsbm(step, st, vs, vs_fast, vs_slow, vs_fast_capture, key, opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')

else: raise ValueError("Invalid algorithm name")


# Result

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
target = torch.from_numpy(np.array(to_int8_rgb(y_test_im)))
fid.update(target, real=True)

def compute_fid(fid, tensor):
    fid.update(tensor, real=False)
    return fid.compute().item()

def compute_fid_test(key):
    preds_list = []
    num = 100
    for _ in range(y_test.shape[0] // num):
        key, subkey1, subkey2 = jax.random.split(key, 3)
        xs = sample_array(x_train, num, subkey1)
        preds = dec(g_vs, model(vs, xs, subkey2))
        preds_list.append(np.array(to_int8_rgb(preds)))
    return compute_fid(fid, torch.from_numpy(np.concatenate(preds_list))), key
    # key, subkey1, subkey2 = jax.random.split(key, 3)
    # xs = sample_array(x_train, y_test.shape[0], subkey1)
    # preds = np.array(to_int8_rgb(dec(g_vs, model(vs, xs, subkey2))))
    # return compute_fid(torch.from_numpy(preds)), key

fid_test, key = compute_fid_test(key)
print(f"FID (test): {fid_test}")

fid = _FID()
selected_indices = np.random.choice(y_train_im.shape[0], y_test.shape[0], replace=False)
target = torch.from_numpy(np.array(to_int8_rgb(y_train_im))[selected_indices])
fid.update(target, real=True)

def compute_fid_train(key):
    preds_list = []
    num = 100
    for _ in range(y_test.shape[0] // num):
        key, subkey1, subkey2 = jax.random.split(key, 3)
        xs = sample_array(x_train, num, subkey1)
        preds = dec(g_vs, model(vs, xs, subkey2))
        preds_list.append(np.array(to_int8_rgb(preds)))
    return compute_fid(fid, torch.from_numpy(np.concatenate(preds_list))), key
    # key, subkey1, subkey2 = jax.random.split(key, 3)
    # xs = sample_array(x_train, y_test.shape[0], subkey1)
    # preds = np.array(to_int8_rgb(dec(g_vs, model(vs, xs, subkey2))))
    # return compute_fid(torch.from_numpy(preds)), key

fid_train, key = compute_fid_train(key)
print(f"FID (train): {fid_train}")

for i in range(10):
    key, subkey1, subkey2 = jax.random.split(key, 3)
    y_eval = jnp.reshape(normalize(dec(g_vs, model(vs, sample_array(x_train, 100, subkey1), subkey2))), (-1, 1, 28, 28))
    vutils.save_image(torch.from_numpy(np.array(y_eval)),
        os.path.join(fig_path, f'result_{i}.png'), nrow=10)


from sklearn.metrics import mean_squared_error
def evaluate_msd(n, key):
    inputs_list = []
    preds_list = []
    num = 100
    for _ in range(n // num):
        key, subkey1, subkey2 = jax.random.split(key, 3)
        xs = sample_array(x_train, num, subkey1)
        xs_im = jnp.reshape(dec(g_vs, xs), (-1, 784))
        preds = jnp.reshape(dec(g_vs, model(vs, xs, subkey2)), (-1, 784))
        inputs_list.append(np.array(normalize(xs_im), dtype=np.float64))
        preds_list.append(np.array(normalize(preds), dtype=np.float64))
    return mean_squared_error(np.concatenate(inputs_list), np.concatenate(preds_list))

key, subkey = jax.random.split(key)
msd = evaluate_msd(10000, subkey)
print(f"MSD: {evaluate_msd(10000, subkey)}")

with open(os.path.join(fig_path, 'scores.pkl'), "wb") as fp:
    pickle.dump({'msd': msd, 'fid_train': fid_train, 'fid_test': fid_test}, fp)

