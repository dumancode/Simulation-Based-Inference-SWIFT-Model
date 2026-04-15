# %% [cell 0]
# If needed: pip install bayesflow tensorflow pandas numpy matplotlib

# %% [cell 1]
import pandas as pd
import numpy as np

# %% [cell 2]
def load_fixations(path):
    names = ['sentID',   'fixNum',  'onset_s',
             'dur_ms',   'wordID',  'x_pix',
             'y_pix',    'line',    'flag1', 'flag2']
    df = pd.read_csv(path, sep=r'\s+', header=None, names=names,
                     usecols=['sentID', 'wordID', 'dur_ms'])
    # sanity filter: throw away micro-saccades < 50 ms
    df = df[df['dur_ms'] >= 50]
    return df.reset_index(drop=True)

# %% [cell 3]
df = load_fixations('../data/fixation_sequences_sample.dat')
print(df.head())

print(df['dur_ms'].describe())

# %% [cell 4]
def sample_prior(batch_shape=None, **meta):
    batch_size = int(np.prod(batch_shape)) if batch_shape is not None else 1

    nu   = np.random.uniform(0.1, 0.9,  batch_size)      # ← 1-D
    r    = np.random.uniform(5. , 20. , batch_size)      # ← 1-D
    mu_T = np.random.uniform(150., 300., batch_size)     # ← 1-D
    eta  = np.random.uniform(1e-4, 1e-2, batch_size)     # ← 1-D
    return dict(nu=nu, r=r, mu_T=mu_T, eta=eta)

# %% [cell 5]
# Bir kere çalıştırın  –  sentID → maksimum wordID
sent_lens = df.groupby("sentID")["wordID"].max().to_dict()

# Bütün cümle kimlikleri
all_sent_ids  = np.array(list(sent_lens.keys()), dtype=int)

# %% [cell 6]
GLOBAL_PAD = max(sent_lens.values())   # e.g. 101

def batch_meta(batch_shape):
    B   = int(batch_shape[0])
    sids = np.random.choice(all_sent_ids, size=B)

    return dict(
        sent_ids = sids.astype(np.int32),
        pad_len  = np.full(B, GLOBAL_PAD, np.int32)   # (B,) filled with SAME value
    )

# %% [cell 7]
def gamma_timer(mu_T, alpha=9):
    rho = alpha / mu_T
    return np.random.gamma(shape=alpha, scale=1.0/rho)

# %% [cell 8]
def swift_baseline(nu, r, mu_T, eta, sent_ids, pad_len):
    """
    Kanallar (hepsi float32)  →  shape (B, T, 1)
        fix_dur        – Gamma‐dağılı fiksasyon süresi          (μ_T)
        fix_word       – Kelime pozisyonu (1..T)               (kontrol)
        sacc_len       – Sakkad uzunluğu (Poisson, λ=r)        (r)
        sacc_dir       – Sakkad yönü {+1}                      (r, ν)
        landing_error  – İniş sapması  N(0, 5·η)               (η)
        skip_flag      – 1 = kelime atlandı                    (ν)
        refix_flag     – 1 = ikinci bakış (refix)              (ν)

    Cümle özeti kanalları → shape (B, 1, 1)
        skip_rate  = skip_flag.mean(axis=1)
        refix_rate = refix_flag.mean(axis=1)
    """
    # -------------- boyutlar -----------------
    sent_ids = np.atleast_1d(sent_ids)
    B        = len(sent_ids)
    T        = int(pad_len) if np.ndim(pad_len) == 0 else int(pad_len[0])

    zeros = lambda: np.zeros((B, T, 1), dtype=np.float32)

    fix_dur, fix_word      = zeros(), zeros()
    sacc_len, sacc_dir     = zeros(), zeros()
    landing_err            = zeros()
    skip_flag, refix_flag  = zeros(), zeros()

    for b, sid in enumerate(sent_ids):
        n_words = sent_lens[int(sid)]

        for w in range(n_words):
            # kelime pozisyonu
            fix_word[b, w, 0] = w + 1

            # fiksasyon süresi
            fix_dur[b, w, 0]  = gamma_timer(mu_T[b])

            # sakkad uzunluğu / yönü
            L = np.random.poisson(r[b])
            sacc_len[b, w, 0] = L
            sacc_dir[b, w, 0] = 1.0          # demo: hep ileri

            # landing error (ölçek büyütüldü)
            landing_err[b, w, 0] = np.random.normal(0.0, 5.0 * eta[b])

            # skip / refix bayrakları  — logistic(ν)
            p_skip = 1 / (1 + np.exp(-20 * (nu[b] - 0.5)))
            skipped = np.random.rand() < p_skip
            skip_flag [b, w, 0] = float(skipped)

            if not skipped:
                # kelime atlanmadı → refix olasılığı da ν’ye bağlı
                refix_flag[b, w, 0] = float(np.random.rand() < p_skip)

    # ---------- cümle-özet kanalları ----------
    # ---------- cümle özetleri ----------
        skip_rate  = skip_flag.mean(axis=1, keepdims=True)   # (B,1,1)
        refix_rate = refix_flag.mean(axis=1, keepdims=True)  # (B,1,1)

        #  (B,1,1)  →  (B,T,1)  — T ekseni kadar kopyala
        skip_rate  = np.repeat(skip_rate,  T, axis=1)
        refix_rate = np.repeat(refix_rate, T, axis=1)


    return dict(
        fix_dur       = fix_dur,
        fix_word      = fix_word,
        sacc_len      = sacc_len,
        sacc_dir      = sacc_dir,
        landing_error = landing_err,
        skip_flag     = skip_flag,
        refix_flag    = refix_flag,
        skip_rate     = skip_rate,
        refix_rate    = refix_rate,
    )

# %% [cell 9]
batch = simulator.sample((2,))        # küçük örnek
print("fix_dur :", batch["fix_dur"].shape)
print("fix_word:", batch["fix_word"].shape)

# %% [cell 10]
# 1) Define your likelihood_wrapper as before
def likelihood_wrapper(nu, r, mu_T, eta, sent_ids, pad_len):
    out = swift_baseline(nu, r, mu_T, eta, sent_ids, pad_len)
    out["obs"]  = out.pop("fix_dur")
    out["mask"] = (out["obs"] != 0)
    return out

# %% [cell 11]
import bayesflow as bf
print(bf.__version__)

def simulator_fn(nu, r, mu_T, eta, sent_ids, pad_len):
    return swift_baseline(nu, r, mu_T, eta, sent_ids, pad_len)

simulator = bf.make_simulator(
    [sample_prior, simulator_fn],   # fix_dur, fix_word döndürüyor
    {},                             # obj_kwargs boş
    batch_meta                      # ← yeni meta fonksiyonu
)

# %% [cell 12]
batch = simulator.sample((4,))

print("All batch keys:", list(batch.keys()))

# %% [cell 13]
import bayesflow as bfBasicWorkflow
import tensorflow as tf

# 1. Ağlar
inference_network = bf.networks.FlowMatching()

summary_network = bf.networks.SetTransformer(
    embed_dims  = (64,),     # bir attention bloğu, embed dim = 64
    num_heads   = (4,),      # o blokta 4 head
    mlp_depths  = (2,),      # o bloktaki FFN derinliği
    mlp_widths  = (128,)     # FFN gizli katman genişliği
)

adapter = (
    bf.Adapter()
      # -------- θ hedefleri --------
      .concatenate(["nu", "r", "mu_T", "eta"], into="inference_variables")

      # -------- eksen düzelt --------
      .squeeze([
          "fix_dur", "fix_word",
          "sacc_len", "sacc_dir",
          "landing_error",
          "skip_flag", "refix_flag","skip_rate","refix_rate"
      ], axis=1)                       # (B, 1, T, 1) → (B, T, 1)

  

      # -------- final concat --------
      .concatenate(
          ["fix_dur", "fix_word",
           "sacc_len", "sacc_dir",
           "landing_error",
           "skip_flag", "refix_flag",
           "skip_rate",  "refix_rate"],
          into="summary_variables"      # shape: (B, T, 9)
      )
)

#Fixation postiation ->  to summary variables use with fix_dur


workflow = bf.BasicWorkflow(
    simulator=simulator,
    inference_network=inference_network,
    summary_network=summary_network,
    adapter=adapter
)

history = workflow.fit_online(
    epochs=50,
    num_batches_per_epoch=100,
    batch_size=64,
    validation_data = 200,         # ← her epoch 200 simülasyon
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="mmd",
    verbose=2
)



print("First 5 losses:", history.history["loss"][:5])

# %% [cell 14]
batch   = simulator.sample((2,))
adapted = adapter(batch)

print("fix_dur shape :", batch["fix_dur"].shape)        # (2, 59, 1)
print("fix_word shape:", batch["fix_word"].shape)       # (2, 59, 1)
print("summary shape :", adapted["summary_variables"].shape)  # (2, 59, 2)

# %% [cell 15]
print("Final training loss:", history.history["loss"][-1])

# %% [cell 16]
# Returns a matplotlib Figure; shows training & (if present) validation loss
import bayesflow.diagnostics as bfd

fig_loss = bfd.plots.loss(history)          # <-- uses the History object
fig_loss.tight_layout()
fig_loss.show()

# %% [cell 17]
import bayesflow.diagnostics as bfd
import matplotlib.pyplot as plt

fig = bfd.plots.loss(
    history,
    smoothing_factor = 0.0      # ← hiçbir smoothing - MA çizgileri kaybolur
)
plt.show()

# %% [cell 18]
import bayesflow.diagnostics as bfd
import matplotlib.pyplot as plt   # sadece gösterim için

# 'history' fit_online'dan dönen keras.callbacks.History nesnesi
fig_loss = bfd.plots.loss(history)   # eğitim (ve varsa validation) kaybı

plt.show()                           # Colab / Jupyter'de grafiği göster

# %% [cell 19]
import bayesflow.diagnostics as bfd
import matplotlib.pyplot as plt
import numpy as np

S = 200                      # kaç farklı veri kümesi?
raw_test = workflow.simulate(batch_shape=(S,))   # simulator → raw dict
test_data = workflow.adapter(raw_test)           # adapt edildi, modelemize uygun

# %% [cell 20]
M = 1000
posterior = workflow.sample(
    num_samples = M,
    conditions  = test_data       # (S, …) boyutunda koşullar
)
# posterior: {'nu': (S,M), 'r': (S,M), ...} gibi

# %% [cell 21]
figs = workflow.plot_default_diagnostics(
    test_data   = raw_test,   # veya S sayısı (örn. 200) => kendisi simüle eder
    num_samples = M
)
# figs = {'loss': Figure, 'recovery': Figure, 'calibration_ecdf': Figure,
#         'z_score_contraction': Figure}

# Hepsini gözle görmek için (Jupyter/Colab):
for name, fig in figs.items():
    print(name)
    fig.show()

# %% [cell 22]
import inspect, bayesflow as bf
import pprint

print("\nApproximators -------------")
import bayesflow.approximators as ap
pprint.pprint([n for n,_ in inspect.getmembers(ap, inspect.isclass)])

print("\nNetworks -------------------")
import bayesflow.networks as nw
pprint.pprint([n for n,_ in inspect.getmembers(nw, inspect.isclass)])

print("\nWorkflows ------------------")
import bayesflow.workflows as wf
pprint.pprint([n for n,_ in inspect.getmembers(wf, inspect.isclass)])

# %% [cell 23]
# ──────────────────────────────────────────────────────────────
# 0. STUB the missing permutations module  (once per session)
# ──────────────────────────────────────────────────────────────
import sys, types, numpy as np

stub_name = "bayesflow.networks.coupling_flow.permutations"
if stub_name not in sys.modules:
    stub = types.ModuleType(stub_name)
    stub.random_permutation   = lambda d: np.arange(d)
    stub.get_all_permutations = lambda d: [np.arange(d)]
    stub.RandomPermutation    = lambda d: np.random.permutation(d)
    sys.modules[stub_name] = stub


# ──────────────────────────────────────────────────────────────
# 1. IMPORTS that do exist in bayesflow-2.0.4
# ──────────────────────────────────────────────────────────────
from bayesflow import make_simulator
from bayesflow.approximators import PointApproximator
from bayesflow.networks      import TimeSeriesNetwork, PointInferenceNetwork
from bayesflow.scores        import MeanScore
import tensorflow as tf
import numpy as np


# ──────────────────────────────────────────────────────────────
# 2.  SIMULATOR  – simplified SWIFT baseline
#     (Replace the three dummy helpers with your real functions
#      if you already defined them earlier.)
# ──────────────────────────────────────────────────────────────
# -- a)  sentence statistics  (dummy 10-word sentence for demo)
all_sentence_ids = np.arange(1)          # only one sentence id
sentence_lens    = {0: 10}               # sentence id 0 has 10 words

# -- b) meta function
def batch_meta(batch_shape):
    B   = int(batch_shape[0])
    sid = np.zeros(B, dtype=int)         # always sentence 0
    return dict(sent_ids=sid, pad_len=10)

# -- c) prior  (ν, r, μT, η)
def sample_prior(batch_size):
    return dict(
        nu   = np.random.uniform(.1, .9,  batch_size),
        r    = np.random.uniform(5., 20., batch_size),
        mu_T = np.random.uniform(150.,300.,batch_size),
        eta  = np.random.uniform(1e-4,1e-2,batch_size)
    )

# -- d) likelihood  (toy scanpath generator)
def swift_simulator(nu, r, mu_T, eta, sent_ids, pad_len):
    B = len(nu)
    fix_dur  = np.random.gamma(shape=9, scale=mu_T/9, size=(B, pad_len))
    fix_word = np.tile(np.arange(1, pad_len+1), (B,1))
    return dict(fix_dur=fix_dur, fix_word=fix_word)

# -- e) wrap for make_simulator
def likelihood_wrapper(nu, r, mu_T, eta, sent_ids, pad_len):
    out = swift_simulator(nu, r, mu_T, eta, sent_ids, pad_len)
    out["obs"]  = out.pop("fix_dur")
    out["mask"] = (out["obs"] != 0)
    return out

simulator = make_simulator([sample_prior, likelihood_wrapper],
                           meta_fn=batch_meta)


# ──────────────────────────────────────────────────────────────
# 3.  ADAPTER  (dict → [obs, mask])
# ──────────────────────────────────────────────────────────────
def adapter(batch):
    obs  = tf.expand_dims(batch["obs"], -1)   # (B,T,1)
    mask = tf.cast(batch["mask"], tf.bool)    # (B,T)
    return [obs, mask]


# ──────────────────────────────────────────────────────────────
# 4.  NETWORKS
# ──────────────────────────────────────────────────────────────
summary_net   = TimeSeriesNetwork(latent_dim=32)
scores_dict   = {"mean": MeanScore()}
inference_net = PointInferenceNetwork(scores=scores_dict,
                                      subnet="mlp",
                                      hidden_units=[64, 64])


# ──────────────────────────────────────────────────────────────
# 5.  APPROXIMATOR  +  TRAIN
# ──────────────────────────────────────────────────────────────
approximator = PointApproximator(
        adapter           = adapter,
        summary_network   = summary_net,
        inference_network = inference_net
)

# two-epoch smoke test
history = approximator.fit(
    simulator        = simulator,   # NOTE: keyword is simulator!
    n_iterations     = 200,
    n_epochs         = 2,
    validation_split = 0.0,
    verbose          = 1,
    save_path        = "./ckpts_point"
)

# %% [cell 24]
import inspect, textwrap
from bayesflow.approximators import ContinuousApproximator

print("Signature:\n", inspect.signature(ContinuousApproximator.__init__))
print("\nDocstring:\n", textwrap.fill(ContinuousApproximator.__doc__, 100))

# %% [cell 25]
import tensorflow as tf
from bayesflow.adapters import Adapter      # this abstract base *is* present

class DictToTensorAdapter(Adapter):
    """Takes {'obs': (B,T), 'mask':(B,T)} and returns
       [obs_expanded, mask_bool] ready for the summary net."""
    def __init__(self, obs_key="obs", mask_key="mask"):
        self.obs_key  = obs_key
        self.mask_key = mask_key

    def __call__(self, data_dict):
        obs  = tf.expand_dims(data_dict[self.obs_key], -1)      # (B,T,1)
        mask = tf.cast(data_dict[self.mask_key], tf.bool)       # (B,T)
        return [obs, mask]

# %% [cell 26]
adapter = DictToTensorAdapter()

# %% [cell 27]
# ----------------------------------------------------------
# 0. imports that EXIST in your wheel
# ----------------------------------------------------------
from bayesflow import make_simulator
from bayesflow.approximators import ContinuousApproximator
from bayesflow.networks      import TimeSeriesNetwork, MLP        # <<<<<<<<<<
from bayesflow.workflows     import BasicWorkflow

import tensorflow as tf
from tensorflow.keras import layers, Model


# ----------------------------------------------------------
# 1. simulator (rename fix_dur -> obs, add mask)
# ----------------------------------------------------------
def simulator_fn(nu, r, mu_T, eta, sent_ids, pad_len):
    out = swift_simulator(nu, r, mu_T, eta, sent_ids, pad_len)
    out["obs"]  = out.pop("fix_dur")        # (B, T)
    out["mask"] = (out["obs"] != 0)
    return out

simulator = make_simulator([sample_prior, simulator_fn],
                           meta_fn=batch_meta)


# ----------------------------------------------------------
# 2. tiny adapter: dict  ->  [obs_expanded, mask_bool]
# ----------------------------------------------------------
def adapter(batch):
    obs  = tf.expand_dims(batch["obs"],  -1)      # (B,T,1)
    mask = tf.cast(batch["mask"], tf.bool)        # (B,T)
    return [obs, mask]


# ----------------------------------------------------------
# 3. networks that DO exist in 2.0.4
# ----------------------------------------------------------
summary_net   = TimeSeriesNetwork(latent_dim=32)      # LSTM encoder
inference_net = MLP(n_parameters=4, hidden_units=[64, 64, 64])   # simple MLP flow


# ----------------------------------------------------------
# 4. ContinuousApproximator
# ----------------------------------------------------------
posterior = ContinuousApproximator(
    adapter            = adapter,
    summary_network    = summary_net,
    inference_network  = inference_net
)


# ----------------------------------------------------------
# 5. workflow / trainer
# ----------------------------------------------------------
workflow = BasicWorkflow(
    generator     = simulator,
    approximator  = posterior,
    storage_path  = "./ckpts_v2"
)


# ----------------------------------------------------------
# 6. smoke-train (2 epochs)
# ----------------------------------------------------------
workflow.train(
    iterations_per_epoch = 200,
    epochs               = 2,
    print_every          = 1
)

# %% [cell 29]
# =============================================================
# 0. Imports – ONLY names you confirmed exist
# =============================================================
from bayesflow import make_simulator
from bayesflow.approximators import PointApproximator
from bayesflow.networks      import TimeSeriesNetwork, PointInferenceNetwork
from bayesflow.workflows     import BasicWorkflow
from bayesflow.scores        import MeanScore          # ✔︎ in your list

import tensorflow as tf


# =============================================================
# 1. Simulator (rename fix_dur → obs, add mask)
# =============================================================
def simulator_fn(nu, r, mu_T, eta, sent_ids, pad_len):
    out = swift_simulator(nu, r, mu_T, eta, sent_ids, pad_len)
    out["obs"]  = out.pop("fix_dur")          # (B, T)
    out["mask"] = (out["obs"] != 0)           # (B, T) boolean
    return out

simulator = make_simulator([sample_prior, simulator_fn],
                           meta_fn=batch_meta)


# =============================================================
# 2. Adapter: dict ➜ [obs_expanded, mask_bool]
# =============================================================
def adapter(batch):
    obs  = tf.expand_dims(batch["obs"], -1)   # (B, T, 1)
    mask = tf.cast(batch["mask"], tf.bool)    # (B, T)
    return [obs, mask]


# =============================================================
# 3. Networks that exist & need no CouplingFlow
# =============================================================
summary_net = TimeSeriesNetwork(latent_dim=32)          # built-in LSTM

scores_dict = {"mean": MeanScore()}                     # REQUIRED dict
inference_net = PointInferenceNetwork(
    scores       = scores_dict,
    subnet       = "mlp",           # default feed-forward
    hidden_units = [64, 64]
)


# =============================================================
# 4. PointApproximator  (MAP / point estimate)
# =============================================================
posterior = PointApproximator(
    adapter           = adapter,
    summary_network   = summary_net,
    inference_network = inference_net
)

# %% [cell 30]
workflow = BasicWorkflow(
    simulator,                     # <- first positional arg
    adapter           = adapter,
    inference_network = inference_net,   # PointInferenceNetwork
    summary_network   = summary_net,
    storage_path      = "./ckpts_point"
)

# %% [cell 32]
from bayesflow.approximators import PointApproximator

approximator = PointApproximator(
    adapter           = adapter,        # your tf-based adapter function
    summary_network   = summary_net,    # TimeSeriesNetwork
    inference_network = inference_net   # PointInferenceNetwork
)

# ----------------------------------------------------------
# 2.  Two-epoch smoke test
# ----------------------------------------------------------
history = approximator.fit(
    generator        = simulator,   # bf.make_simulator object
    n_iterations     = 200,         # batches per epoch   (smoke test)
    n_epochs         = 2,           # epochs
    validation_split = 0.0,         # set >0 for val loss if you like
    verbose          = 1,           # prints every epoch
    save_path        = "./ckpts_point"   # folder for weights (optional)
)
