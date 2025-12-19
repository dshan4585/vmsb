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
from flax import linen as nn

# Parameter

cfg = get_cfg('cfg', f'{base_dir}/cfg/default_pretrain_alae.py')
key = jax_random_key_with_settings(cfg.seed)

# Data

emnist_train_np = np.load(os.path.join(data_dir, "emnist_image_train.npy")).reshape((-1, 28, 28, 1))
mnist_train_np = np.load(os.path.join(data_dir, "mnist_image_train.npy")).reshape((-1, 28, 28, 1))
emnist_test_np = np.load(os.path.join(data_dir, "emnist_image_test.npy")).reshape((-1, 28, 28, 1))
mnist_test_np = np.load(os.path.join(data_dir, "mnist_image_test.npy")).reshape((-1, 28, 28, 1))

#
mnist_all_np = np.concatenate((mnist_train_np, mnist_test_np), 0)
emnist_all_np = np.concatenate((emnist_train_np, emnist_test_np), 0)
#

if cfg.gen_type == 'mnist':
    y_train = jax.device_put(mnist_all_np)
elif cfg.gen_type == 'emnist':
    y_train = jax.device_put(emnist_all_np)
elif cfg.gen_type == 'all':
    y_train = jax.device_put(np.concatenate((mnist_all_np, emnist_all_np), 0))

if cfg.gen_type == 'mnist':
    y_test = jax.device_put(mnist_test_np)
elif cfg.gen_type == 'emnist':
    y_test = jax.device_put(emnist_test_np)
elif cfg.gen_type == 'all':
    y_test = jax.device_put(emnist_test_np)

class Feature(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(1024)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = nn.Dense(1024)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = nn.Dense(1024)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = nn.Dense(128, use_bias=False)(x)
        return x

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

class Discriminator(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(1024)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = nn.Dense(1024)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = nn.Dense(1024)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        x = nn.Dense(1)(x)
        return x

from flax.training import train_state

class TrainState(train_state.TrainState):
    batch_stats: Any

g_opt = optax.adamw(3e-4, b1 = 0.9)
e_opt = optax.adamw(3e-4, b1 = 0.9)
f_opt = optax.adamw(3e-5, b1 = 0.9)
d_opt = optax.adamw(3e-4, b1 = 0.9)

f = Feature()
key, subkey1, subkey2 = jax.random.split(key, 3)
f_vs = flax.core.FrozenDict(f.init(subkey1, jax.random.normal(subkey2, (1, 128))))
f_st = f_opt.init(f_vs['params'])

e = Encoder()
key, subkey1, subkey2 = jax.random.split(key, 3)
e_vs = flax.core.FrozenDict(e.init(subkey1, sample_array(y_train, cfg.batch_size, subkey2), train=False))
e_params = e_vs['params']
e_batch_stats = e_vs['batch_stats']

e_st = TrainState.create(
  apply_fn=e.apply,
  params=e_params,
  batch_stats=e_batch_stats,
  tx=e_opt
)

g = Generator()
key, subkey1, subkey2 = jax.random.split(key, 3)
g_vs = flax.core.FrozenDict(g.init(subkey1, jax.random.normal(subkey2, (1,128)), train=False))
g_params = g_vs['params']
g_batch_stats = g_vs['batch_stats']

g_st = TrainState.create(
  apply_fn=g.apply,
  params=g_params,
  batch_stats=g_batch_stats,
  tx=g_opt
)

d = Feature()
key, subkey1, subkey2 = jax.random.split(key, 3)
d_vs = flax.core.FrozenDict(d.init(subkey1, jax.random.normal(subkey2, (1, 128))))
d_st = d_opt.init(d_vs['params'])

# Function

disc = jax.jit(flax.linen.apply(lambda d, x: d(x), d))
enc = jax.jit(flax.linen.apply(lambda e, x, t: e(x, t), e), static_argnums=2)
dec = jax.jit(flax.linen.apply(lambda g, z, t: g(z, t), g), static_argnums=2)
feat = jax.jit(flax.linen.apply(lambda f, x: f(x), f))

def disc_loss(e_ps, e_st, d_vs, g_st, f_vs, key):
    n = cfg.batch_size
    k1, k2 = jax.random.split(key, 2)

    ft = feat(f_vs, jax.random.normal(k1, (n, 128)))

    x, _ = g_st.apply_fn({'params': g_st.params, 'batch_stats': g_st.batch_stats}, x=ft, train=True, mutable=['batch_stats'])
    y = sample_array(y_train, n, k2)

    en_x, updates = e_st.apply_fn(
        {'params': e_ps, 'batch_stats': e_st.batch_stats},
        x=x, train=True, mutable=['batch_stats'])

    en_y, _ = e_st.apply_fn(
        {'params': e_ps, 'batch_stats': e_st.batch_stats},
        x=y, train=True, mutable=['batch_stats'])

    logits_x = disc(d_vs, en_x)
    logits_y = disc(d_vs, en_y)

    return -(
        jnp.mean(jax.nn.log_sigmoid(-logits_x)) + \
        jnp.mean(jax.nn.log_sigmoid( logits_y))), flax.core.FrozenDict(updates)

def gen_loss(g_ps, g_st, f_vs, e_st, d_vs, key):
    n = cfg.batch_size

    ft = feat(f_vs, jax.random.normal(key, (n, 128)))

    x, updates = g_st.apply_fn({'params': g_ps, 'batch_stats': g_st.batch_stats}, x=ft, train=True, mutable=['batch_stats'])

    en, _ = e_st.apply_fn(
        {'params': e_st.params, 'batch_stats': e_st.batch_stats},
        x=x, train=True, mutable=['batch_stats'])
    logits = disc(d_vs, en)

    return -jnp.mean(logits), flax.core.FrozenDict(updates)

def ae_loss(g_ps, g_st, e_ps, e_st, f_vs, d_vs, key):
    n = cfg.batch_size

    ft = feat(f_vs, jax.random.normal(key, (n, 128)))

    x, _ = g_st.apply_fn({'params': g_ps, 'batch_stats': g_st.batch_stats}, x=ft, train=True, mutable=['batch_stats'])

    en, _ = e_st.apply_fn(
        {'params': e_ps, 'batch_stats': e_st.batch_stats},
        x=x, train=True, mutable=['batch_stats'])

    return 0.5 * jnp.mean(jax.lax.square(ft - en))

data_path = f'{base_dir}/data/{cfg.gen_type}_alae'
fig_path = f'{base_dir}/fig/{cfg.gen_type}_alae'

if not os.path.exists(data_path): os.makedirs(data_path)
if not os.path.exists(fig_path): os.makedirs(fig_path)

@functools.partial(jax.jit, static_argnums=(7, 8))
def train_gan(g_st, e_st, f_st, d_st, f_vs, d_vs, key, f_update_fn, d_update_fn):
    key, subkey, subkey2, subkey3 = jax.random.split(key, 4)

    def gen_loss_fn(g_ps, f_ps):
        return gen_loss(g_ps, g_st, {**f_vs, 'params': f_ps}, e_st, d_vs, subkey)
    def disc_loss_fn(e_ps, d_ps):
        return disc_loss(e_ps, e_st, {**d_vs, 'params': d_ps}, g_st, f_vs, subkey2)
    def ae_loss_fn(g_ps, e_ps):
        return ae_loss(g_ps, g_st, e_ps, e_st, f_vs, d_vs, subkey3)

    g_ps = g_st.params
    e_ps = e_st.params
    _, f_ps = f_vs.pop('params')
    _, d_ps = d_vs.pop('params')

    (g_loss, g_updates), (g_grads_gen, f_grads) = jax.value_and_grad(gen_loss_fn, argnums=(0,1), has_aux=True)(g_ps, f_ps)
    (_, e_updates), (e_grads_disc, d_grads) = jax.value_and_grad(disc_loss_fn, argnums=(0,1), has_aux=True)(e_ps, d_ps)
    _, (g_grads_ae, e_grads_ae) = jax.value_and_grad(ae_loss_fn, argnums=(0,1))(g_ps, e_ps)

    g_grads = jax.tree_util.tree_map(lambda x, y: x + y, g_grads_gen, g_grads_ae)
    e_grads = jax.tree_util.tree_map(lambda x, y: x + y, e_grads_disc, e_grads_ae)

    g_st_new = g_st.apply_gradients(grads=g_grads)
    g_st_new = g_st_new.replace(batch_stats=g_updates['batch_stats'])

    e_st_new = e_st.apply_gradients(grads=e_grads)
    e_st_new = e_st_new.replace(batch_stats=e_updates['batch_stats'])

    d_us, d_st_new = d_update_fn(d_grads, d_st, d_ps)
    d_ps_new = optax.apply_updates(d_ps, d_us)
    d_vs_new = flax.core.FrozenDict({**d_vs, "params": d_ps_new})

    f_us, f_st_new = f_update_fn(f_grads, f_st, f_ps)
    f_ps_new = optax.apply_updates(f_ps, f_us)
    f_vs_new = flax.core.FrozenDict({**f_vs, "params": f_ps_new})

    return g_st_new, e_st_new, f_vs_new, d_vs_new, g_loss, key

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

# print("[1]")

fid = _FID()
target = torch.from_numpy(np.array(to_int8_rgb(y_test[:1000])))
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
        key, subkey = jax.random.split(key, 2)
        ys = sample_array(y_train, num, subkey)
        es = enc({'params': e_st.params, 'batch_stats': e_st.batch_stats}, ys, False)
        ds = dec({'params': g_st.params, 'batch_stats': g_st.batch_stats}, es, False)
        preds = jnp.reshape(ds, (-1, 1, 28, 28))
        preds_list.append(np.array(to_int8_rgb(preds)))

    eval_steps.append(step)
    eval_scores.append(compute_fid(torch.from_numpy(np.concatenate(preds_list))))
    return key

if cfg.alg_name == 'gan':
    progress_bar = tqdm(range(1, cfg.max_step + 1))

    for step in progress_bar:
        g_st, e_st, f_vs, d_vs, loss, key = train_gan(g_st, e_st, f_st, d_st, f_vs, d_vs, key, f_opt.update, d_opt.update)
        progress_bar.set_description(f'loss [{loss: >13.5f}]')
        if step % cfg.eval_itvl == 0: key = evaluate(step, key)

else: raise ValueError("Invalid algorithm name")

end_time = datetime.now()

for i in range(10):
    key, subkey = jax.random.split(key, 2)

    y_eval = jnp.reshape(normalize(dec({'params': g_st.params, 'batch_stats': g_st.batch_stats}, feat(f_vs, jax.random.normal(subkey, (100, 128))), False)), (-1, 1, 28, 28))
    vutils.save_image(torch.from_numpy(np.array(y_eval)),
        os.path.join(fig_path, f'result_{i}.png'), nrow=10)

print(f"FID: {eval_scores}")
print(f"Elapsed: {end_time - start_time}")

import pickle

with open(os.path.join(fig_path, 'scores.pkl'), "wb") as fp:
    pickle.dump(eval_scores, fp)

import pickle

def paramsave(path, g_st, e_st):
    g_ckpt = {'params': jax.tree_util.tree_map(lambda leaf: np.array(leaf), g_st.params).unfreeze(), 'batch_stats': jax.tree_util.tree_map(lambda leaf: np.array(leaf), g_st.batch_stats).unfreeze()}

    with open(os.path.join(path, 'g_param.pkl'), 'wb') as file:
        pickle.dump(g_ckpt, file)


    e_ckpt = {'params': jax.tree_util.tree_map(lambda leaf: np.array(leaf), e_st.params).unfreeze(), 'batch_stats': jax.tree_util.tree_map(lambda leaf: np.array(leaf), e_st.batch_stats).unfreeze()}

    with open(os.path.join(path, 'e_param.pkl'), 'wb') as file:
        pickle.dump(e_ckpt, file)

def paramload(path):
    with open(os.path.join(path, 'g_param.pkl'), 'rb') as file:
        g_ckpt = pickle.load(file)
    with open(os.path.join(path, 'e_param.pkl'), 'rb') as file:
        e_ckpt = pickle.load(file)
    return flax.core.FrozenDict(jax.tree_util.tree_map(lambda leaf: np.array(leaf), g_ckpt)), flax.core.FrozenDict(jax.tree_util.tree_map(lambda leaf: np.array(leaf), e_ckpt))

paramsave(data_path, g_st, e_st)
