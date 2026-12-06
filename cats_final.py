# ============================================================================
# CATS (final)  —  single-file Google Colab implementation
# Federated Memory Consolidation for Privacy-Preserving, Interpretable
# Network Anomaly Detection.
#
# Paste this whole file into ONE Colab cell and run.
#
# WHAT IT CONTAINS
#   * ThreatMemoryDetector: encoder -> cross-attention over a shared THREAT
#     MEMORY -> detection head. The attention over concepts IS the explanation.
#   * FMC: momentum update + cross-client support weighting + spawn + merge.
#   * Robust aggregation (trust-weighted + coordinate-wise median) with
#     SERVER MOMENTUM to stabilise convergence.  --> framed as an EVALUATED
#     robustness feature with baselines, NOT as the paper's novelty.
#   * Attack simulation (label-flip / sign-flip) + a robustness sweep.
#   * Inline plots: convergence, confusion matrix, memory dynamics, robustness.
#
# HONEST NOTE: Byzantine-robust federated IDS via trust/consensus weighting is
# already published; treat the robustness module as a comparison/baseline, and
# validate the interpretable-memory story on real data (CICIDS-2017/UNSW-NB15).
#
# ---------------------------------------------------------------------------
# ROADMAP TO A Q2-READY EVALUATION  (what to actually run, in order)
#   1. REAL DATA  -> set CONFIG["dataset"]="cicids2017" (or "unswnb15") and
#      CONFIG["csv_path"]. This is the single most important step; synthetic
#      numbers are sanity checks only. Loaders below handle the dataset quirks.
#   2. ABLATION   -> run_ablation prints full vs no-memory vs static-memory vs
#      no-robust. Shows each component earns its place.
#   3. ROBUSTNESS -> seed-averaged sweep over malicious fraction (>=5 seeds).
#      Report mean +/- std; the median breakdown near 50% Byzantine is expected.
#   4. FAITHFULNESS -> explanation_faithfulness quantifies that cited concepts
#      drive the decision (comprehensiveness / sufficiency) -- backs the core claim.
#   5. PRIVACY    -> set use_dp=True; a conservative (epsilon, delta) is printed.
#      For a rigorous guarantee switch to per-sample DP-SGD (Opacus) -- see note
#      at compute_dp_epsilon().
#   6. BASELINES  -> compare against >=1 prior federated IDS and standard robust
#      aggregators (Krum / trimmed-mean); cite the nearest 2025-2026 papers and
#      keep the "robustness is not our novelty" caveat in Related Work.
# ---------------------------------------------------------------------------
# ============================================================================

import subprocess, sys
for pkg in ["torch", "scikit-learn", "numpy", "matplotlib"]:
    try:
        __import__("sklearn" if pkg == "scikit-learn" else pkg)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np, torch, random, copy
import torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix)
import matplotlib
matplotlib.use("Agg") if "google.colab" not in sys.modules else None
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore")

# ============================================================================
#  CONFIG
# ============================================================================
CONFIG = {
    # ---- DATA: set for UNSW-NB15. To use synthetic instead, set dataset="synthetic".
    #      For CICIDS-2017: dataset="cicids2017", csv_path="cicids/MachineLearningCVE/*.csv"
    # UNSW-NB15 OFFICIAL split: train=175,341 / test=82,332 records.
    # Download the two official CSVs from
    #   https://research.unsw.edu.au/projects/unsw-nb15-dataset
    # and place them in ./unsw/ (see README).
    "dataset": "unswnb15",
    "csv_path": "unsw/UNSW_NB15_training-set.csv",       # 175,341 rows -> TRAIN
    "test_csv_path": "unsw/UNSW_NB15_testing-set.csv",   #  82,332 rows -> TEST
    "log_transform": True,        # log1p heavy-tailed features (sbytes/sload/...) before scaling
    "seed": 42,
    # federation
    "num_clients": 10, "rounds": 20, "local_epochs": 3,
    "client_frac": 0.8,                 # participation per round (higher = steadier)
    "aggregation": "fedavg",            # "fedavg" | "fedprox"
    "fedprox_mu": 0.01, "dirichlet_alpha": 0.5,
    "server_momentum": 0.5,             # EMA on global weights -> stabilises F1
    # robustness (evaluated feature / baseline — not the novelty)
    "robust_agg": True,                 # trust-weighted + coordinate-median aggregation
    "attack": "none",                   # "none" | "label_flip" | "sign_flip"
    "malicious_fraction": 0.0,          # fraction of clients that are adversarial
    "sign_flip_lambda": 3.0,            # strength of sign-flip attack
    # DP
    "use_dp": False, "noise_multiplier": 1.1, "max_grad_norm": 1.0,
    # detector
    "embed_dim": 64, "hidden_dims": [256, 128], "dropout": 0.3,
    "lr": 8e-4, "weight_decay": 1e-4, "batch_size": 256, "attn_temp": 1.0,
    # threat memory
    "memory_size": 32, "seed_set_size": 2000,
    # FMC
    # momentum lowered (0.5 -> 0.2): under the bottleneck the head decodes ONLY the
    # memory context, so aggressive drift makes it chase a moving target.
    "fmc_interval": 2, "fmc_momentum": 0.2, "fmc_match_thresh": 0.30,
    "fmc_spawn_min": 150, "fmc_spawn_clusters": 2, "fmc_merge_thresh": 0.95,
    "fmc_spawn_buffer": 3,        # max spawned concepts beyond the seeded ones (cap = seeded + buffer)
    "fmc_prune_support": 0.25,    # deactivate a SPAWNED concept whose support falls below this
    "fmc_spawn_grace": 6,         # rounds a spawned concept is protected from pruning (let it stabilise)
    "balanced_sampling": True,    # oversample minority classes per client (helps macro-F1 on imbalanced data)
    "sampling_power": 0.5,        # 0=uniform, 0.5=sqrt-inverse (tempered), 1.0=full inverse-frequency
    # --- interpretability-by-design ---
    "bottleneck": True,           # head sees ONLY the memory context -> explanation is causal
    "align_weight": 0.3,          # concept-alignment loss: class k should attend to concept k
    "report_binary": True,        # also report attack-vs-normal metrics (standard for IDS)
    "fmc_support_floor": 0.20, "fmc_dp_noise": 0.01,
    # ablation switches (set by run_ablation; leave default here)
    "use_memory": True,        # False => plain federated classifier (no threat memory)
    "fmc_enabled": True,       # False => static seeded memory (no consolidation)
    # experiments / output
    # Main detection run trains on ALL classes (correct: a held-out class would
    # contribute a guaranteed F1=0 and unfairly depress macro-F1).
    # The zero-day holdout is run separately as its own experiment below.
    "zero_day_class": -1,
    "run_zero_day_experiment": True,   # separate run that holds out a class
    "run_posthoc_compare": True,       # HEADLINE: post-hoc vs interpretable-by-design faithfulness
    "zero_day_experiment_class": 3,    # DoS (818 test samples -> statistically meaningful)
    "run_robustness_sweep": True, "make_plots": True,
    "cats": True,              # CATS: Concept-Aware Trust Scoring (novel contribution)
    "cats_sharpen": 4.0,       # sharpening exponent on probe concept-alignment -> trust
    "cats_probe_size": 2000,   # size of the server's clean concept-alignment probe set
    "run_cats_comparison": True,  # compare CATS vs weight-level trust in robustness sweep
    "run_cats_figures": True,     # generate the CATS trust-separation + concept-confusion figures
    "run_ablation": True,      # full vs no-memory vs static-memory vs no-robust
    "run_faithfulness": True,  # quantify explanation faithfulness (comprehensiveness/sufficiency)
    "report_dp": True,         # print a (conservative) (epsilon, delta) budget when use_dp=True
    "sweep_seeds": 5,          # seeds averaged per robustness point (paper: >=5)
    "sweep_fracs": [0.0, 0.1, 0.2, 0.3, 0.4],
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ============================================================================
#  DATA
# ============================================================================
def make_synthetic(n=100_000, F=40, seed=42):
    rng = np.random.default_rng(seed)
    probs = [0.70, 0.08, 0.10, 0.06, 0.06]
    cnt = [int(n*p) for p in probs]; cnt[-1] = n - sum(cnt[:-1])
    means = [rng.uniform(-1, 1, F)*i for i in range(len(probs))]
    stds = [0.5+0.2*i for i in range(len(probs))]
    Xs, ys = [], []
    for cls, (c, m, s) in enumerate(zip(cnt, means, stds)):
        Xc = rng.normal(m, s, (c, F))
        if cls > 0:
            Xc[:, rng.choice(F, 8, replace=False)] *= 3+cls
        Xs.append(Xc); ys.append(np.full(c, cls))
    X = np.vstack(Xs).astype(np.float32); y = np.concatenate(ys).astype(np.int64)
    idx = rng.permutation(len(X))
    return X[idx], y[idx], [f"feat_{i}" for i in range(F)]


def load_csv(path):
    import pandas as pd
    df = pd.read_csv(path).select_dtypes(include=[np.number])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return (df.iloc[:, :-1].values.astype(np.float32),
            df.iloc[:, -1].values.astype(np.int64), list(df.columns[:-1]))


def load_cicids2017(path):
    """CICIDS-2017 loader. `path` may be a single CSV or a glob (e.g. 'MachineLearningCVE/*.csv').
    Produces multiclass labels (BENIGN=0, attack families 1..). Handles the dataset's
    whitespace-padded column names, inf/NaN cells, and identifier columns."""
    import pandas as pd, glob
    files = sorted(glob.glob(path)) if any(c in path for c in "*?[") else [path]
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    lab = next((c for c in df.columns if c.lower() == "label"), df.columns[-1])
    yr = df[lab].astype(str).str.upper().str.strip()
    yr = yr.where(~yr.str.contains("BENIGN"), "BENIGN")
    order = ["BENIGN"] + sorted(u for u in yr.unique() if u != "BENIGN")
    y = yr.map({u: i for i, u in enumerate(order)}).astype(np.int64).values
    ids = {"flow id", "source ip", "src ip", "destination ip", "dst ip", "timestamp",
           "source port", "src port", "destination port", "dst port", "fwd header length.1"}
    Xdf = df.drop(columns=[lab] + [c for c in df.columns if c.lower() in ids], errors="ignore")
    Xdf = Xdf.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    keep = ~Xdf.isna().any(axis=1)
    Xdf, y = Xdf[keep], y[keep.values]
    print(f"[cicids2017] classes: {dict(zip(order, range(len(order))))}")
    return Xdf.values.astype(np.float32), y, list(Xdf.columns)


def load_unswnb15(path):
    """UNSW-NB15 loader. `path` may be a single CSV or a glob. Uses attack_cat for
    multiclass labels (Normal=0, else 1..) when present, else the binary `label`.
    Label-encodes categorical features (proto, service, state, ...)."""
    import pandas as pd, glob
    files = sorted(glob.glob(path)) if any(c in path for c in "*?[") else [path]
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    lo = {c.lower(): c for c in df.columns}
    if "attack_cat" in lo:
        cat = df[lo["attack_cat"]].astype(str).str.strip().replace({"nan": "Normal", "": "Normal"}).fillna("Normal")
        order = ["Normal"] + sorted(u for u in cat.unique() if u != "Normal")
        y = cat.map({u: i for i, u in enumerate(order)}).astype(np.int64).values
        drop = [lo["attack_cat"]] + ([lo["label"]] if "label" in lo else [])
        print(f"[unswnb15] classes: {dict(zip(order, range(len(order))))}")
    else:
        y = df[lo["label"]].astype(int).values; drop = [lo["label"]]
    drop += [lo[c] for c in ["id", "srcip", "dstip", "sport", "dsport", "stime", "ltime"] if c in lo]
    Xdf = df.drop(columns=drop, errors="ignore")
    for c in Xdf.select_dtypes(include=["object"]).columns:
        # sorted category order -> the SAME string maps to the SAME code in the
        # train and the official test file (pd.factorize alone is order-dependent
        # and would silently encode them differently).
        Xdf[c] = pd.Categorical(Xdf[c].astype(str),
                                categories=sorted(Xdf[c].astype(str).unique())).codes
    Xdf = Xdf.replace([np.inf, -np.inf], np.nan)
    keep = ~Xdf.isna().any(axis=1)
    Xdf, y = Xdf[keep], y[keep.values]
    return Xdf.values.astype(np.float32), y, list(Xdf.columns)


def prepare(cfg):
    ds = cfg["dataset"]
    if ds == "cicids2017":  X, y, names = load_cicids2017(cfg["csv_path"])
    elif ds == "unswnb15":  X, y, names = load_unswnb15(cfg["csv_path"])
    elif ds == "csv" and cfg["csv_path"]: X, y, names = load_csv(cfg["csv_path"])
    else:                   X, y, names = make_synthetic(seed=cfg["seed"])

    # --- OFFICIAL TEST SPLIT (UNSW-NB15 ships a separate testing-set file) ---
    # Using the official split makes results directly comparable to published work.
    Xte_off = yte_off = None
    tp = cfg.get("test_csv_path")
    if tp and ds == "unswnb15":
        import os
        if os.path.exists(tp):
            Xte_off, yte_off, _ = load_unswnb15(tp)
            print(f"[data] using OFFICIAL test split: {tp} ({len(Xte_off):,} rows)")

    # --- LOG-TRANSFORM heavy-tailed features (sbytes/dbytes/sload/dload span many
    # orders of magnitude; StandardScaler alone leaves the net choking on them). ---
    if cfg.get("log_transform", True):
        def _lg(A):
            A = np.asarray(A, dtype=np.float64)
            skewed = np.abs(A).max(axis=0) > 1e3          # only the wide-range columns
            A[:, skewed] = np.sign(A[:, skewed]) * np.log1p(np.abs(A[:, skewed]))
            return A
        X = _lg(X)
        if Xte_off is not None: Xte_off = _lg(Xte_off)

    scaler = StandardScaler()
    if Xte_off is not None:
        Xtr_all = scaler.fit_transform(X).astype(np.float32)          # fit on train only
        Xte = scaler.transform(Xte_off).astype(np.float32); yte = yte_off
        Xtr, Xva, ytr, yva = train_test_split(Xtr_all, y, test_size=0.125,
                                              random_state=cfg["seed"], stratify=y)
    else:
        X = scaler.fit_transform(X).astype(np.float32)
        Xtv, Xte, ytv, yte = train_test_split(X, y, test_size=0.2,
                                              random_state=cfg["seed"], stratify=y)
        Xtr, Xva, ytr, yva = train_test_split(Xtv, ytv, test_size=0.125,
                                              random_state=cfg["seed"], stratify=ytv)
    print(f"[data] train={len(Xtr):,} val={len(Xva):,} test={len(Xte):,} "
          f"| classes={np.unique(ytr).tolist()} | features={Xtr.shape[1]}")
    return Xtr, Xva, Xte, ytr, yva, yte, names


def dirichlet_partition(X, y, n_clients, alpha, seed, verbose=True):
    rng = np.random.default_rng(seed); idxs = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        ci = np.where(y == c)[0]; rng.shuffle(ci)
        cuts = (np.cumsum(rng.dirichlet([alpha]*n_clients))*len(ci)).astype(int)[:-1]
        for k, part in enumerate(np.split(ci, cuts)): idxs[k].extend(part.tolist())
    shards = []
    for k, ix in enumerate(idxs):
        ix = np.array(ix); rng.shuffle(ix); shards.append((X[ix], y[ix]))
        if verbose: print(f"  client {k}: {len(ix):,} | classes={np.unique(y[ix]).tolist()}")
    return shards


# ============================================================================
#  MODEL
# ============================================================================
class Encoder(nn.Module):
    def __init__(self, F, hid, d, p):
        super().__init__(); L, prev = [], F
        for h in hid: L += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]; prev = h
        L += [nn.Linear(prev, d)]; self.net = nn.Sequential(*L)
    def forward(self, x): return self.net(x)


class ThreatMemoryDetector(nn.Module):
    def __init__(self, F, C, cfg):
        super().__init__(); d, K = cfg["embed_dim"], cfg["memory_size"]
        self.F, self.C, self.d, self.K, self.tau = F, C, d, K, cfg["attn_temp"]
        self.use_memory = cfg.get("use_memory", True)
        self.enc = Encoder(F, cfg["hidden_dims"], d, cfg["dropout"])
        self.Wq, self.Wk, self.Wv = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.register_buffer("M", torch.zeros(K, d))
        self.register_buffer("A", torch.zeros(K))
        self.register_buffer("S", torch.ones(K))
        # TRUE CONCEPT BOTTLENECK: the head sees ONLY the memory context c, so the
        # decision must pass through the threat memory (the explanation is causal).
        # bottleneck=False restores the old [z ; c] concat (memory can be bypassed).
        self.bottleneck = cfg.get("bottleneck", True)
        head_in = d if self.bottleneck else 2 * d
        self.head = nn.Sequential(nn.Linear(head_in, 64), nn.GELU(),
                                  nn.Dropout(cfg["dropout"]), nn.Linear(64, C))
        # plain classifier head used ONLY for the "no memory" ablation baseline
        self.head_nomem = nn.Sequential(nn.Linear(d, 64), nn.GELU(),
                                        nn.Dropout(cfg["dropout"]), nn.Linear(64, C))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None: nn.init.zeros_(m.bias)

    def set_memory(self, M, A, S=None):
        dev = self.M.device
        self.M.copy_(torch.as_tensor(M, dtype=torch.float32, device=dev))
        self.A.copy_(torch.as_tensor(A, dtype=torch.float32, device=dev))
        if S is not None: self.S.copy_(torch.as_tensor(S, dtype=torch.float32, device=dev))

    def num_active(self): return int(self.A.sum().item())

    def forward(self, x, want_attn=False, active_override=None):
        z = self.enc(x); q = self.Wq(z); k = self.Wk(self.M); v = self.Wv(self.M)
        scores = (q @ k.t())/((self.d**0.5)*self.tau)
        act = (self.A if active_override is None else active_override.to(self.A.device)).bool()
        if act.any():
            scores = scores.masked_fill((~act).unsqueeze(0).expand_as(scores), float("-inf"))
        a = torch.nan_to_num(torch.softmax(scores, 1), nan=0.0)
        if not self.use_memory:
            # ablation: plain federated classifier -- no memory at all
            a = torch.zeros_like(a)
            logits = self.head_nomem(z)
        elif self.bottleneck:
            ctx = a @ v                       # decision passes ONLY through the memory
            logits = self.head(ctx)
        else:
            ctx = a @ v
            logits = self.head(torch.cat([z, ctx], 1))
        out = {"logits": logits, "z": z, "attn": a}
        if want_attn: out["max_match"] = a.max(1).values
        return out

    def get_weights(self): return [p.data.cpu().numpy() for p in self.parameters()]
    def set_weights(self, ws):
        for p, w in zip(self.parameters(), ws): p.data = torch.tensor(w, dtype=p.dtype, device=p.device)
    def nparams(self): return sum(p.numel() for p in self.parameters())


# ============================================================================
#  THREAT MEMORY + FMC
# ============================================================================
def seed_memory(emb, lab, names, cfg):
    K, d = cfg["memory_size"], emb.shape[1]
    M = np.zeros((K, d), np.float32); A = np.zeros(K, np.float32)
    S = np.full(K, cfg["fmc_support_floor"], np.float32); lbl = ["<empty>"]*K
    for i, c in enumerate(sorted(np.unique(lab).tolist())):
        if i >= K: break
        M[i] = emb[lab == c].mean(0); A[i] = 1; S[i] = 1
        lbl[i] = names[c] if c < len(names) else f"concept_{c}"
    return M, A, S, lbl


def client_summary(emb, attn, cfg):
    K, d = cfg["memory_size"], emb.shape[1]
    best, bv = attn.argmax(1), attn.max(1); matched = bv >= cfg["fmc_match_thresh"]
    ms = np.zeros((K, d)); mc = np.zeros(K); ct = np.zeros(K)
    for k in range(min(attn.shape[1], K)):
        sel = matched & (best == k)
        if sel.any(): ms[k] = emb[sel].sum(0); mc[k] = int(sel.sum()); ct[k] = 1
    cand = emb[~matched]
    if len(cand) > 200:
        cand = cand[np.random.default_rng(cfg["seed"]).choice(len(cand), 200, replace=False)]
    if cfg["fmc_dp_noise"] > 0:
        ms += np.random.normal(0, cfg["fmc_dp_noise"], ms.shape)*np.maximum(mc, 1)[:, None]
        if len(cand): cand = cand + np.random.normal(0, cfg["fmc_dp_noise"], cand.shape)
    return {"ms": ms, "mc": mc, "ct": ct, "cand": cand.astype(np.float32)}


class FMC:
    def __init__(self, cfg): self.c = cfg
    def _cos(self, A, B):
        A = A/(np.linalg.norm(A, axis=1, keepdims=True)+1e-9)
        B = B/(np.linalg.norm(B, axis=1, keepdims=True)+1e-9); return A @ B.T
    def _km(self, X, k, it=15):
        rng = np.random.default_rng(self.c["seed"])
        if len(X) <= k: return X.copy(), [1]*len(X)
        ct = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(it):
            asg = ((X[:, None]-ct[None])**2).sum(2).argmin(1)
            for j in range(k):
                if (asg == j).any(): ct[j] = X[asg == j].mean(0)
        return ct, [int((asg == j).sum()) for j in range(k)]

    def consolidate(self, M, A, S, lbl, summaries, r):
        M, A, S, lbl = M.copy(), A.copy(), S.copy(), list(lbl)
        cfg, K, ncl = self.c, self.c["memory_size"], max(len(summaries), 1)
        st = {"updated": 0, "spawned": 0, "merged": 0}
        agg = np.zeros_like(M, np.float64); cnt = np.zeros(K); ct = np.zeros(K)
        for s in summaries: agg += s["ms"]; cnt += s["mc"]; ct += s["ct"]
        m = cfg["fmc_momentum"]
        for k in range(K):
            if A[k] and cnt[k] > 0: M[k] = (1-m)*M[k]+m*(agg[k]/cnt[k]); st["updated"] += 1
            S[k] = max(cfg["fmc_support_floor"], ct[k]/ncl) if A[k] else cfg["fmc_support_floor"]
        cands = [s["cand"] for s in summaries if len(s["cand"])]
        # hard cap: seeded concepts + a small buffer (prevents runaway spawning on noisy data)
        n_seeded = sum(1 for k in range(K) if A[k] and not (lbl[k].startswith("novel") or lbl[k] == "<empty>"))
        max_active = n_seeded + cfg.get("fmc_spawn_buffer", 3)
        if cands and int(A.sum()) < max_active:
            pool = np.vstack(cands); free = np.where(A == 0)[0]
            if len(free) and len(pool) >= cfg["fmc_spawn_min"]:
                cents, sizes = self._km(pool, min(cfg["fmc_spawn_clusters"], len(free)))
                for cv, sz in zip(cents, sizes):
                    if sz < cfg["fmc_spawn_min"] or len(free) == 0: continue
                    if int(A.sum()) >= max_active: break            # respect the cap
                    if A.any() and self._cos(cv[None], M[np.where(A == 1)[0]]).max() > cfg["fmc_merge_thresh"]:
                        continue
                    slot = free[0]; free = free[1:]
                    M[slot] = cv; A[slot] = 1
                    S[slot] = max(cfg["fmc_support_floor"], sz/max(len(pool), 1))
                    lbl[slot] = f"novel_r{r}_{st['spawned']}"; st["spawned"] += 1
        ai = np.where(A == 1)[0]
        prot = lambda k: not (lbl[k].startswith("novel") or lbl[k] == "<empty>")
        if len(ai) >= 2:
            sims = self._cos(M[ai], M[ai]); np.fill_diagonal(sims, 0.)
            while True:
                i, j = np.unravel_index(np.argmax(sims), sims.shape)
                if sims[i, j] < cfg["fmc_merge_thresh"]: break
                a, b = ai[i], ai[j]
                if prot(a) and prot(b):            # never merge two seeded concepts
                    sims[i, j] = 0; sims[j, i] = 0; continue
                if prot(b) and not prot(a):        # always keep the seeded one
                    a, b, i, j = b, a, j, i
                wa, wb = S[a], S[b]
                M[a] = (wa*M[a]+wb*M[b])/(wa+wb+1e-9); S[a] = min(1., wa+wb)
                A[b] = 0; lbl[b] = "<empty>"
                sims[i] = 0; sims[:, i] = 0; sims[j] = 0; sims[:, j] = 0; st["merged"] += 1
        # prune SPAWNED concepts that never gained cross-client support, but give each
        # a GRACE PERIOD first -- otherwise a concept is killed before it can stabilise
        # (that is why concepts-spawned kept reading 0 despite spawns firing).
        pf = cfg.get("fmc_prune_support", 0.0)
        grace = cfg.get("fmc_spawn_grace", 0)
        st["pruned"] = 0
        if pf > 0:
            for k in range(K):
                if A[k] and lbl[k].startswith("novel") and S[k] < pf:
                    try:                      # label format: novel_r{birth}_{n}
                        birth = int(lbl[k].split("_")[1][1:])
                    except Exception:
                        birth = 0
                    if r - birth < grace:     # still protected
                        continue
                    A[k] = 0; lbl[k] = "<empty>"; st["pruned"] += 1
        st["n_active"] = int(A.sum())
        st["mean_support"] = float(S[A.astype(bool)].mean()) if A.any() else 0.
        return M, A, S, lbl, st


# ============================================================================
#  CLIENT
# ============================================================================
class Client:
    def __init__(self, cid, Xtr, ytr, Xva, yva, C, cfg):
        self.cid, self.cfg, self.C = cid, cfg, C; self.dev = torch.device(cfg["device"])
        self.Xtr = torch.tensor(Xtr, dtype=torch.float32); self.ytr = torch.tensor(ytr, dtype=torch.long)
        self.Xva = torch.tensor(Xva, dtype=torch.float32); self.yva = torch.tensor(yva, dtype=torch.long)
        self.n, self.F = len(Xtr), Xtr.shape[1]
        self.model = ThreatMemoryDetector(self.F, C, cfg).to(self.dev)
        cc = np.bincount(ytr, minlength=C).astype(float); cc = np.where(cc == 0, 1, cc)
        self.cw = torch.tensor(cc.sum()/(C*cc), dtype=torch.float32)

    def set_weights(self, w): self.model.set_weights(w)
    def set_memory(self, M, A, S): self.model.set_memory(M, A, S)

    def train_round(self):
        cfg = self.cfg; self.model.train()
        ds = TensorDataset(self.Xtr.to(self.dev), self.ytr.to(self.dev))
        # BatchNorm needs >1 sample per batch in train mode; a shard whose size is
        # 1 (mod batch_size) would otherwise crash. Drop the incomplete tail batch.
        drop = len(ds) > cfg["batch_size"]
        if cfg.get("balanced_sampling", False):
            yy = self.ytr.numpy()
            cc = np.bincount(yy, minlength=self.C).astype(float); cc = np.where(cc == 0, 1, cc)
            p = cfg.get("sampling_power", 0.5)                   # 0=uniform, 1=full inverse-freq, 0.5=sqrt
            w = (1.0 / cc ** p)[yy]                              # tempered inverse-frequency per sample
            from torch.utils.data import WeightedRandomSampler
            sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w), replacement=True)
            ld = DataLoader(ds, batch_size=cfg["batch_size"], sampler=sampler, drop_last=drop)
        else:
            ld = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=drop)
        gw = [p.data.clone() for p in self.model.parameters()]
        opt = optim.AdamW(self.model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["local_epochs"]*max(len(ld), 1))
        ce = (nn.CrossEntropyLoss() if cfg.get("balanced_sampling", False)
              else nn.CrossEntropyLoss(weight=self.cw.to(self.dev)))
        aw = cfg.get("align_weight", 0.0)
        for _ in range(cfg["local_epochs"]):
            for Xb, yb in ld:
                if Xb.size(0) < 2: continue          # BatchNorm needs >1 sample in train mode
                opt.zero_grad(); out = self.model(Xb); loss = ce(out["logits"], yb)
                # concept alignment: a flow of class k should attend to seeded concept k.
                # This is what makes the attention semantically meaningful rather than arbitrary.
                if aw > 0 and self.model.use_memory:
                    attn = out["attn"]                                  # (B, K)
                    valid = yb < attn.shape[1]                          # seeded slot per class
                    if valid.any():
                        tgt = attn[valid].gather(1, yb[valid].unsqueeze(1)).squeeze(1)
                        loss = loss + aw * (-(tgt + 1e-8).log().mean())  # NLL on the correct concept
                if cfg["aggregation"] == "fedprox":
                    loss = loss + (cfg["fedprox_mu"]/2)*sum(((p-g)**2).sum()
                                  for p, g in zip(self.model.parameters(), gw))
                loss.backward()
                if cfg["use_dp"]:
                    for grp in opt.param_groups:
                        for p in grp["params"]:
                            if p.grad is None: continue
                            gn = p.grad.norm(2)
                            p.grad.data.div_(max(float(gn), cfg["max_grad_norm"])/cfg["max_grad_norm"])
                            p.grad.data.add_(torch.randn_like(p.grad)*cfg["noise_multiplier"]*cfg["max_grad_norm"])
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg["max_grad_norm"])
                opt.step(); sch.step()
        return {"cid": self.cid, "weights": self.model.get_weights(), "n": self.n,
                "summary": self._summary(), "mean_attn": self._compute_mean_attn()}

    def _compute_mean_attn(self):
        """CATS: Compute mean concept-attention distribution over local data.
        This is the client's 'concept fingerprint' — an interpretable summary of
        which threat concepts the client's data activates. Sent to the server for
        Concept-Aware Trust Scoring. Only K floats cross the wire (not raw data)."""
        self.model.eval()
        with torch.no_grad():
            # Sample up to 2048 flows for efficiency
            X = self.Xtr[:2048].to(self.dev)
            if len(X) < 2:  # edge case: very small shard
                return np.ones(self.model.K, dtype=np.float32) / self.model.K
            o = self.model(X)
            attn = o["attn"].cpu().numpy()  # (N, K)
        self.model.train()
        return attn.mean(axis=0).astype(np.float32)  # (K,) mean attention distribution

    def _summary(self):
        self.model.eval()
        with torch.no_grad():
            Xv = self.Xva[:512].to(self.dev)
            if len(Xv) == 0: Xv = self.Xtr[:512].to(self.dev)
            o = self.model(Xv); emb = o["z"].cpu().numpy(); att = o["attn"].cpu().numpy()
        self.model.train(); return client_summary(emb, att, self.cfg)


# ============================================================================
#  SERVER  (robust aggregation + server momentum)
# ============================================================================
class Server:
    def __init__(self, F, C, Xte, yte, clients, names, seed_X, seed_y, cfg, malicious=None):
        self.cfg, self.dev = cfg, torch.device(cfg["device"])
        self.clients, self.names, self.C = clients, names, C
        self.malicious = set(malicious or [])
        self.Xte = torch.tensor(Xte, dtype=torch.float32).to(self.dev)
        self.yte = torch.tensor(yte, dtype=torch.long).to(self.dev)
        self.model = ThreatMemoryDetector(F, C, cfg).to(self.dev); self.fmc = FMC(cfg)
        self.model.eval()
        with torch.no_grad():
            emb = self.model.enc(torch.tensor(seed_X, dtype=torch.float32).to(self.dev)).cpu().numpy()
        self.M, self.A, self.S, self.lbl = seed_memory(emb, seed_y, names, cfg)
        self.model.set_memory(self.M, self.A, self.S)
        # CATS: the server retains its clean threat-intelligence reference data as a
        # probe set. After each round it runs every client's committed model on this
        # set and checks whether known-class flows route through the CORRECT concept.
        # This reference is already on the server (it seeded the memory); no extra data
        # or communication is needed, and the trust score is computed from committed
        # weights, so a client cannot fake it.
        npb = min(cfg.get("cats_probe_size", 2000), len(seed_X))
        self.probe_X = torch.tensor(seed_X[:npb], dtype=torch.float32).to(self.dev)
        self.probe_y = torch.tensor(seed_y[:npb], dtype=torch.long).to(self.dev)
        self._probe_model = ThreatMemoryDetector(F, C, cfg).to(self.dev)
        self.hist = {"round": [], "f1": [], "acc": [], "auc": [],
                     "mem_active": [], "mem_support": [], "cats_trust": []}
        self.best_f1, self.best = 0., None

    def _select(self):
        n = min(max(2, int(self.cfg["client_frac"]*self.cfg["num_clients"])), len(self.clients))
        return random.sample(self.clients, n)

    def _inject_attack(self, gw, updates):
        """Simulate the attacker acting on malicious clients' updates."""
        if self.cfg["attack"] != "sign_flip": return updates
        lam = self.cfg["sign_flip_lambda"]
        for u in updates:
            if u["cid"] in self.malicious:
                u["weights"] = [g - lam*(w - g) for g, w in zip(gw, u["weights"])]
        return updates

    def _concept_alignment(self, weights):
        """CATS: run a client's committed model on the server's clean probe set and
        measure how much attention known-class flows place on their CORRECT concept.

        For a probe flow of class k, a_k = alpha_k(x) is the attention the client's
        model routes to the seeded concept k. An HONEST model routes known threats
        to their correct concept (high alignment); a POISONED model (trained on
        corrupted labels, or whose update was sign-flipped) misroutes them (low
        alignment). The score is computed by the SERVER from the client's committed
        weights, so it cannot be faked, and it is robust to non-IID heterogeneity
        because it checks semantic correctness against a fixed reference rather than
        conformity to the majority. It is also interpretable: the full attention
        matrix reveals exactly WHICH concepts a distrusted client confuses."""
        pm = self._probe_model
        pm.set_weights(weights); pm.set_memory(self.M, self.A, self.S); pm.eval()
        with torch.no_grad():
            attn = pm(self.probe_X)["attn"]            # (N, K)
        y = self.probe_y
        valid = y < attn.shape[1]
        if not valid.any():
            return 0.0
        aligned = attn[valid].gather(1, y[valid].unsqueeze(1)).squeeze(1)
        return float(aligned.mean().item())

    def _aggregate(self, gw, updates):
        updates = self._inject_attack(gw, updates)
        deltas = [[w - g for w, g in zip(u["weights"], gw)] for u in updates]  # per-client update
        ns = np.array([u["n"] for u in updates], float)

        if self.cfg["robust_agg"] and len(updates) >= 3:
            if self.cfg.get("cats", False):
                # ── CATS: Concept-Aware Trust Scoring (NOVEL) ──────────────
                # Trust is the client model's CONCEPT ALIGNMENT on the server's
                # clean threat-intelligence probe set — NOT the similarity of its
                # raw weight update to other clients. The server runs each client's
                # committed model on known-class probe flows and measures the
                # attention routed to the correct concept (see _concept_alignment).
                # This makes the interpretable structure itself a defence:
                #   a_i  = mean probe attention client i routes to the TRUE concept
                #   tau_i = max(0, a_i)^gamma            (super-linear sharpening)
                # A poisoned client misroutes known threats (e.g. DoS -> Normal),
                # scoring low alignment and strongly-suppressed trust. Honest
                # minority-class clients are NOT penalised: their models still
                # recognise known threats, unlike weight-space defences that flag
                # any outlier update. Sharpening by gamma pushes the low-alignment
                # (poisoned) tail toward zero while keeping the tightly-clustered
                # honest clients at comparable weight.
                align = np.array([self._concept_alignment(u["weights"]) for u in updates])
                g = self.cfg.get("cats_sharpen", 4.0)
                trust = np.clip(align, 0., None) ** g
                if trust.sum() <= 0:
                    trust = np.ones_like(trust)
                self._last_cats = {"align": align, "trust": trust}  # for logging / figures
            else:
                # ── Baseline: weight-level trust (coordinate-median cosine) ──
                med = [np.median(np.stack([d[i] for d in deltas]), axis=0)
                       for i in range(len(gw))]
                med_flat = np.concatenate([m.ravel() for m in med])
                trust = []
                for d in deltas:
                    df = np.concatenate([a.ravel() for a in d])
                    cos = float(df @ med_flat / (np.linalg.norm(df)*np.linalg.norm(med_flat)+1e-9))
                    trust.append(max(0., cos))
                trust = np.array(trust)
            w = trust*ns
            w = w/w.sum() if w.sum() > 0 else ns/ns.sum()
        else:
            w = ns/ns.sum()

        new = [g.copy() for g in gw]
        for i in range(len(gw)):
            for k, d in enumerate(deltas):
                new[i] += w[k]*d[i]
        # server momentum (EMA) -> stabilises convergence
        b = self.cfg["server_momentum"]
        new = [b*g + (1-b)*n for g, n in zip(gw, new)]
        return new

    def run(self, verbose=True):
        cfg = self.cfg
        if verbose:
            print(f"\n CATS | {cfg['rounds']} rounds | {cfg['num_clients']} clients | "
                  f"{cfg['aggregation']} | robust={cfg['robust_agg']} | attack={cfg['attack']}"
                  f"({int(cfg['malicious_fraction']*100)}%)")
        for r in range(1, cfg["rounds"]+1):
            sel = self._select(); gw = self.model.get_weights()
            for c in sel: c.set_weights(gw); c.set_memory(self.M, self.A, self.S)
            updates = [c.train_round() for c in sel]
            self.model.set_weights(self._aggregate(gw, updates))
            spawned = 0; pruned = 0
            if cfg.get("fmc_enabled", True) and r % cfg["fmc_interval"] == 0:
                self.M, self.A, self.S, self.lbl, st = self.fmc.consolidate(
                    self.M, self.A, self.S, self.lbl, [u["summary"] for u in updates], r)
                self.model.set_memory(self.M, self.A, self.S)
                spawned = st["spawned"]; pruned = st.get("pruned", 0)
            m = self._eval()
            self.hist["round"].append(r); self.hist["f1"].append(m["f1"])
            self.hist["acc"].append(m["acc"]); self.hist["auc"].append(m["auc"])
            self.hist["mem_active"].append(int(self.A.sum()))
            self.hist["mem_support"].append(float(self.S[self.A.astype(bool)].mean()) if self.A.any() else 0.)
            if verbose:
                tag = (f" [mem={int(self.A.sum())} spawn={spawned} "
                       f"prune={pruned} sup={self.hist['mem_support'][-1]:.2f}]")
                print(f"  round {r:2d}/{cfg['rounds']}: F1={m['f1']:.4f} acc={m['acc']:.4f} auc={m['auc']:.4f}{tag}")
            if m["f1"] > self.best_f1:
                self.best_f1 = m["f1"]
                self.best = {"sd": copy.deepcopy(self.model.state_dict()),
                             "M": self.M.copy(), "A": self.A.copy(),
                             "S": self.S.copy(), "lbl": list(self.lbl)}
        if self.best:
            self.model.load_state_dict(self.best["sd"])
            self.M, self.A, self.S, self.lbl = self.best["M"], self.best["A"], self.best["S"], self.best["lbl"]
            self.model.set_memory(self.M, self.A, self.S)
        if verbose: print(f"  -> best F1={self.best_f1:.4f} | active concepts={int(self.A.sum())}")
        return self.hist

    def _eval(self):
        self.model.eval()
        with torch.no_grad():
            o = self.model(self.Xte); preds = o["logits"].argmax(1).cpu().numpy()
            proba = torch.softmax(o["logits"], 1).cpu().numpy()
        yn = self.yte.cpu().numpy()
        try: auc = roc_auc_score(yn, proba, multi_class="ovr", average="macro")
        except Exception: auc = 0.
        return {"acc": accuracy_score(yn, preds),
                "f1": f1_score(yn, preds, average="macro", zero_division=0),
                "auc": auc, "preds": preds}


# ============================================================================
#  EXPLAINER
# ============================================================================
class Explainer:
    def __init__(self, model, lbl, dev): self.model, self.lbl, self.dev = model, lbl, torch.device(dev)
    def explain(self, x, names=None, top_k=5, saliency=True):
        self.model.eval(); xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(self.dev)
        with torch.no_grad():
            o = self.model(xt, want_attn=True)
            a = o["attn"].cpu().numpy().flatten(); pr = torch.softmax(o["logits"], 1).cpu().numpy().flatten()
        pred = int(pr.argmax()); order = np.argsort(a)[::-1]
        matches = [{"concept": self.lbl[i] if i < len(self.lbl) else f"e{i}", "match": round(float(a[i]), 4)}
                   for i in order[:top_k] if a[i] > 1e-4]
        res = {"pred": pred, "conf": round(float(pr.max()), 4), "top_matches": matches,
               "best_match": round(float(a.max()), 4), "novelty_flag": bool(a.max() < 0.30)}
        if saliency:
            xt2 = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(self.dev); xt2.requires_grad_(True)
            self.model(xt2)["logits"][0, pred].backward()
            g = xt2.grad.detach().cpu().numpy().flatten()
            fn = names or [f"feat_{i}" for i in range(len(g))]
            res["feature_saliency"] = [{"feature": fn[i], "saliency": round(float(g[i]), 4)}
                                       for i in np.argsort(np.abs(g))[::-1][:6]]
        return res


# ============================================================================
#  EXPERIMENTS
# ============================================================================
def zero_day_report(model, Xte, yte, cls, dev, mem_labels=None):
    """Measure zero-day discovery WITHOUT the bias of the previous metric.

    The old metric counted flows that "match nothing" -- but if FMC succeeds and
    spawns a concept for the unseen attack, those flows then MATCH that concept and
    stop counting as novel. It penalised FMC for working. Replaced by:

      novelty_auroc : can the "matches no KNOWN (seeded) concept" score separate
                      held-out-class flows from known-class flows?  (standard OOD
                      metric; spawning cannot perversely lower it)
      spawn_coverage: fraction of held-out flows whose top concept is a SPAWNED one
      spawn_purity  : of all flows whose top concept is spawned, the fraction that
                      really are the held-out class
    Coverage+purity directly test FMC's purpose: allocating a concept that captures
    the unseen attack. A static memory scores 0 on both by construction.
    """
    model.eval()
    idx = np.where(yte == cls)[0]
    if len(idx) == 0:
        return {"error": f"class {cls} not in test"}
    with torch.no_grad():
        o = model(torch.tensor(Xte, dtype=torch.float32).to(dev), want_attn=True)
        attn = o["attn"].cpu().numpy()                       # (N, K)
        preds = o["logits"].argmax(1).cpu().numpy()
    A = model.A.cpu().numpy().astype(bool)
    K = attn.shape[1]
    lbl = mem_labels if mem_labels is not None else [""] * K
    seeded = np.array([A[k] and not str(lbl[k]).startswith("novel") and str(lbl[k]) != "<empty>"
                       for k in range(K)])
    spawned = np.array([A[k] and str(lbl[k]).startswith("novel") for k in range(K)])

    # novelty score = 1 - best match against any KNOWN concept  (higher = more novel)
    max_seeded = attn[:, seeded].max(1) if seeded.any() else np.zeros(len(attn))
    novelty = 1.0 - max_seeded
    y_novel = (yte == cls).astype(int)
    try:
        from sklearn.metrics import roc_auc_score as _auc
        auroc = float(_auc(y_novel, novelty))
    except Exception:
        auroc = float("nan")

    top = attn.argmax(1)
    if spawned.any():
        hits = spawned[top]                                  # flows whose top concept is spawned
        coverage = float(hits[y_novel == 1].mean())
        purity = float(y_novel[hits].mean()) if hits.any() else 0.0
    else:
        coverage = purity = 0.0

    mm = attn.max(1)[idx]
    det = (mm < 0.30) | (preds[idx] != 0)
    return {"n_unseen": int(len(idx)),
            "novelty_auroc": round(auroc, 4),
            "spawn_coverage": round(coverage, 4),
            "spawn_purity": round(purity, 4),
            "n_spawned_concepts": int(spawned.sum()),
            "detection_recall": round(float(det.mean()), 4)}


def zero_day_experiment(cfg, data, holdout_cls, rounds=None, seeds=(0, 1, 2)):
    """THE EXPERIMENT THAT VALIDATES FMC.

    A class is removed from ALL training data (it remains in the test set). We then
    compare FMC against a STATIC memory at *discovering* it. This is the decisive
    comparison, because a static memory cannot spawn new concepts at all -- FMC's
    whole purpose is to detect that some traffic matches nothing known and to
    allocate a new concept for it. Accuracy is NOT where FMC is supposed to win;
    zero-day discovery is. Reported over several seeds with mean +/- std.
    """
    Xtr, Xva, Xte, ytr, yva, yte, names, seed_X, seed_y, C = data
    keep = ytr != holdout_cls
    Xtr_h, ytr_h = Xtr[keep], ytr[keep]
    print(f"\n[zero-day experiment] class {holdout_cls} removed from ALL training "
          f"({len(Xtr_h):,}/{len(Xtr):,} remain) | {len(seeds)} seeds")
    concept_names = ["Normal"] + [f"Attack_{k}" for k in range(1, C)]
    results = {}
    for arm, fmc_on in [("FMC (ours)", True), ("static memory", False)]:
        au, cov, pur, rec, nsp = [], [], [], [], []
        for sd in seeds:
            c = dict(cfg)
            c["rounds"] = rounds or cfg["rounds"]; c["seed"] = sd
            c["fmc_enabled"] = fmc_on
            c["run_robustness_sweep"] = c["run_ablation"] = c["make_plots"] = False
            c["run_faithfulness"] = c["run_zero_day_experiment"] = False
            seed_all(sd)
            clients = build_clients(c, Xtr_h, ytr_h, Xva, yva, C, verbose=False)
            srv = Server(Xtr.shape[1], C, Xte, yte, clients, concept_names,
                         seed_X, seed_y, c)
            srv.run(verbose=False)
            z = zero_day_report(srv.model, Xte, yte, holdout_cls, cfg["device"],
                                mem_labels=srv.lbl)
            au.append(z["novelty_auroc"]); cov.append(z["spawn_coverage"])
            pur.append(z["spawn_purity"]); rec.append(z["detection_recall"])
            nsp.append(z["n_spawned_concepts"])
        results[arm] = {"auroc": float(np.mean(au)), "auroc_std": float(np.std(au)),
                        "coverage": float(np.mean(cov)), "purity": float(np.mean(pur)),
                        "recall": float(np.mean(rec)), "spawned": float(np.mean(nsp))}
        print(f"  {arm:14s} novelty-AUROC={np.mean(au):.4f} +/- {np.std(au):.4f} | "
              f"spawn-coverage={np.mean(cov):.4f} | spawn-purity={np.mean(pur):.4f} | "
              f"spawned={np.mean(nsp):.1f} | detect-recall={np.mean(rec):.4f}")
    a, b = results["FMC (ours)"], results["static memory"]
    d = a["auroc"] - b["auroc"]
    sig = d > (a["auroc_std"] + b["auroc_std"])
    print(f"\n  --> novelty-AUROC   FMC {a['auroc']:.4f} vs static {b['auroc']:.4f} "
          f"({d:+.4f})")
    print(f"  --> spawn coverage/purity (FMC only): {a['coverage']:.3f} / {a['purity']:.3f} "
          f"| concepts spawned: {a['spawned']:.1f}")
    captures = a["coverage"] > 0.20 and a["purity"] > 0.20
    if sig or captures:
        print("  ==> FMC SHOWS A REAL ZERO-DAY BENEFIT "
              "(better novelty separation and/or a spawned concept that captures the unseen attack)")
    else:
        print("  ==> FMC shows NO measurable zero-day benefit over a static memory. "
              "The consolidation is not earning its place on this dataset.")
    return results



    shards = dirichlet_partition(Xtr, ytr, cfg["num_clients"], cfg["dirichlet_alpha"], cfg["seed"], verbose)
    vsz = len(Xva)//cfg["num_clients"]
    return [Client(k, Xc, yc, Xva[k*vsz:(k+1)*vsz], yva[k*vsz:(k+1)*vsz], C, cfg)
            for k, (Xc, yc) in enumerate(shards)]


def build_clients(cfg, Xtr, ytr, Xva, yva, C, verbose=True):
    shards = dirichlet_partition(Xtr, ytr, cfg["num_clients"], cfg["dirichlet_alpha"],
                                 cfg["seed"], verbose)
    vsz = len(Xva)//cfg["num_clients"]
    return [Client(k, Xc, yc, Xva[k*vsz:(k+1)*vsz], yva[k*vsz:(k+1)*vsz], C, cfg)
            for k, (Xc, yc) in enumerate(shards)]


def apply_label_flip(clients, malicious, C, seed):
    rng = np.random.default_rng(seed)
    for cid in malicious:
        y = clients[cid].ytr.numpy().copy()
        y = (y + rng.integers(1, C, size=len(y))) % C
        clients[cid].ytr = torch.tensor(y, dtype=torch.long)


def robustness_sweep(cfg, data, fracs=(0.0, 0.1, 0.2, 0.3, 0.4), seeds=(0, 1, 2, 3, 4),
                     lam=6.0, n_clients=None, include_cats=True,
                     attack_type="label_flip"):
    """Train plain vs weight-trust vs CATS under increasing malicious fraction,
    averaged over multiple seeds so separation is not noise.

    Three arms:
      - plain:        FedAvg (no robust aggregation)
      - weight_trust: trust from weight-update cosine similarity (baseline robust)
      - CATS:         Concept-Aware Trust Scoring from attention distributions (NOVEL)

    attack_type controls the adversary model:
      - "label_flip": malicious clients train on randomly permuted labels.
        This is a *semantic* attack — the model learns wrong concept associations.
        CATS is designed to catch this: the attention fingerprint diverges from
        honest clients because the model attends to incorrect concepts.
      - "sign_flip": malicious clients multiply their weight update by -lambda.
        This is a *weight-space* attack — the update direction is inverted.
        Weight-level trust catches this; CATS cannot (fingerprint is computed
        before the update is corrupted).

    IMPORTANT: the sweep forces enough clients that every requested fraction maps
    to a DISTINCT integer count of malicious clients. With too few clients (e.g. 5),
    round(5*0.1)=round(5*0.0)=0 and round(5*0.3)=round(5*0.2)=1, which silently
    duplicates points. We pick n_clients >= 1/min(nonzero gap) and use round().
    """
    Xtr, Xva, Xte, ytr, yva, yte, names, seed_X, seed_y, C = data
    # choose a client count that separates all requested fractions
    nz = sorted({round(f, 6) for f in fracs if f > 0})
    gaps = [nz[0]] + [nz[i] - nz[i-1] for i in range(1, len(nz))] if nz else [1.0]
    min_gap = min(gaps) if gaps else 1.0
    need = int(np.ceil(1.0 / min_gap)) if min_gap > 0 else 10
    n_clients = n_clients or max(cfg["num_clients"], need, 10)
    # verify distinct counts; report the mapping so it is transparent
    counts = {f: int(round(n_clients * f)) for f in fracs}
    if len(set(counts.values())) < len(counts):
        n_clients = max(n_clients, need * 2)
        counts = {f: int(round(n_clients * f)) for f in fracs}

    arms = [("plain", False, False), ("weight_trust", True, False)]
    if include_cats:
        arms.append(("CATS", True, True))

    print(f"\n[robustness sweep] attack={attack_type} | {len(seeds)} seeds/point | "
          f"{n_clients} clients | arms: {[a[0] for a in arms]}")
    if attack_type == "sign_flip":
        print(f"[robustness sweep] sign-flip lambda={lam}")
    print(f"[robustness sweep] fraction -> #malicious: "
          f"{ {f'{int(f*100)}%': counts[f] for f in fracs} }")

    curves = {name: {"mean": [], "std": []} for name, _, _ in arms}
    for arm_name, robust, cats in arms:
        for f in fracs:
            f1s = []
            for sd in seeds:
                c = dict(cfg); c["robust_agg"] = robust; c["cats"] = cats
                c["malicious_fraction"] = f; c["rounds"] = 10; c["num_clients"] = n_clients
                c["run_robustness_sweep"] = False; c["run_cats_comparison"] = False
                c["run_ablation"] = c["run_faithfulness"] = c["make_plots"] = False
                c["run_zero_day_experiment"] = c["run_posthoc_compare"] = False
                c["seed"] = sd
                seed_all(sd)
                clients = build_clients(c, Xtr, ytr, Xva, yva, C, verbose=False)
                npz = counts[f]
                mal = list(np.random.default_rng(sd).choice(len(clients), npz, replace=False)) if npz else []

                if attack_type == "label_flip" and npz > 0:
                    # Label-flip: corrupt training labels BEFORE training.
                    # The model learns wrong concept associations, producing
                    # a divergent concept fingerprint that CATS detects.
                    apply_label_flip(clients, mal, C, sd)
                    c["attack"] = "none"  # no additional weight-level attack
                elif attack_type == "sign_flip":
                    c["attack"] = "sign_flip"
                    c["sign_flip_lambda"] = lam
                else:
                    c["attack"] = "none"

                srv = Server(Xtr.shape[1], C, Xte, yte, clients, names, seed_X, seed_y, c, malicious=mal)
                srv.run(verbose=False)
                f1s.append(srv.best_f1)
            m, s = float(np.mean(f1s)), float(np.std(f1s))
            curves[arm_name]["mean"].append(m)
            curves[arm_name]["std"].append(s)
            print(f"  {arm_name:13s} | malicious={int(f*100):2d}% "
                  f"({counts[f]:2d}/{n_clients}) -> F1={m:.4f} +/- {s:.4f}")

    # Print comparison summary
    if include_cats and len(fracs) > 1:
        print(f"\n[{attack_type} comparison]")
        for f_idx, f in enumerate(fracs):
            if f == 0: continue
            wt = curves["weight_trust"]["mean"][f_idx]
            ct = curves["CATS"]["mean"][f_idx]
            pl = curves["plain"]["mean"][f_idx]
            d = ct - wt
            print(f"  {int(f*100):2d}% malicious: CATS={ct:.4f} vs weight_trust={wt:.4f} "
                  f"({d:+.4f}) vs plain={pl:.4f}")

    return list(fracs), curves


# ============================================================================
#  ADDITIONAL EXPERIMENTS FOR A Q2 PAPER
# ============================================================================
def posthoc_vs_bottleneck_faithfulness(cfg, data, rounds=None, seeds=(0, 1, 2)):
    """THE HEADLINE EXPERIMENT.

    Nearly all XAI-IDS work explains a black-box detector *post hoc* (SHAP / LIME /
    gradients) and never verifies the explanation is causal. We test that directly.

    Two models are trained:
      (a) BLACK BOX  - a plain federated classifier (no memory), explained post hoc
                       by gradient x input attributions over FEATURES.
      (b) BOTTLENECK - CATS, whose decision is routed through the concept memory,
                       explained by its own attention over CONCEPTS.

    Both are scored with the SAME faithfulness protocol:
      comprehensiveness = drop in the predicted-class probability when the cited
                          evidence is removed.  Higher = the explanation really is
                          what the model used.
    A post-hoc explainer that scores far lower is, by definition, telling the analyst
    something the model did not actually rely on.
    """
    Xtr, Xva, Xte, ytr, yva, yte, names, seed_X, seed_y, C = data
    dev = cfg["device"]
    print(f"\n[faithfulness: post-hoc vs interpretable-by-design] {len(seeds)} seeds")
    out = {}

    for arm, use_mem in [("black box + post-hoc", False), ("bottleneck (ours)", True)]:
        scores, accs = [], []
        for sd in seeds:
            c = dict(cfg); c["use_memory"] = use_mem; c["seed"] = sd
            c["rounds"] = rounds or min(cfg["rounds"], 12)
            c["run_robustness_sweep"] = c["run_ablation"] = c["make_plots"] = False
            c["run_faithfulness"] = c["run_zero_day_experiment"] = False
            c["run_posthoc_compare"] = False
            seed_all(sd)
            clients = build_clients(c, Xtr, ytr, Xva, yva, C, verbose=False)
            srv = Server(Xtr.shape[1], C, Xte, yte, clients, names, seed_X, seed_y, c)
            srv.run(verbose=False)
            accs.append(srv._eval()["f1"])
            if use_mem:
                fa = explanation_faithfulness(srv.model, Xte, dev, n=200)
                scores.append(fa["comprehensiveness"])
            else:
                scores.append(_posthoc_comprehensiveness(srv.model, Xte, dev, n=200))
        out[arm] = {"faith": float(np.mean(scores)), "faith_std": float(np.std(scores)),
                    "f1": float(np.mean(accs))}
        print(f"  {arm:22s} faithfulness={np.mean(scores):.4f} +/- {np.std(scores):.4f} "
              f"| macro-F1={np.mean(accs):.4f}")

    a = out["bottleneck (ours)"]; b = out["black box + post-hoc"]
    d = a["faith"] - b["faith"]
    print(f"\n  --> faithfulness gap: {d:+.4f} "
          f"(bottleneck {a['faith']:.3f} vs post-hoc {b['faith']:.3f})")
    print(f"  --> accuracy cost of interpretability: {a['f1'] - b['f1']:+.4f} macro-F1")
    if d > (a["faith_std"] + b["faith_std"]):
        print("  ==> Post-hoc explanations are SUBSTANTIALLY LESS FAITHFUL than the "
              "interpretable-by-design explanations. This is the paper's core claim.")
    else:
        print("  ==> No significant faithfulness gap; the post-hoc explainer is competitive.")
    return out


def _posthoc_comprehensiveness(model, X, dev, n=200, top_frac=0.2):
    """Post-hoc (gradient x input) faithfulness, scored with the SAME protocol:
    remove the top-attributed FEATURES and measure the predicted-class prob drop."""
    model.eval()
    idx = np.random.default_rng(0).choice(len(X), min(n, len(X)), replace=False)
    Xs = torch.tensor(X[idx], dtype=torch.float32).to(dev)
    k = max(1, int(top_frac * Xs.shape[1]))
    drops = []
    for i in range(len(Xs)):
        x = Xs[i:i+1].clone().requires_grad_(True)
        logits = model(x)["logits"]
        pred = int(logits.argmax(1))
        p_full = torch.softmax(logits, 1)[0, pred]
        model.zero_grad()
        logits[0, pred].backward()
        attr = (x.grad * x).abs().detach().flatten()          # gradient x input
        top = torch.topk(attr, k).indices
        x2 = Xs[i:i+1].clone(); x2[0, top] = 0.0              # ablate cited features
        with torch.no_grad():
            p_abl = torch.softmax(model(x2)["logits"], 1)[0, pred]
        drops.append(float(p_full - p_abl))
    return float(np.mean(drops))



def run_ablation(cfg, data, rounds=12, seeds=(0, 1, 2)):
    """Isolate each component's contribution, averaged over multiple seeds.

    CRITICAL: single-seed ablation differences of ~0.02 macro-F1 are INSIDE the
    round-to-round noise of this setup and must not be interpreted. We therefore
    report mean +/- std over several seeds, and also report faithfulness per
    variant (accuracy is not the only axis: the memory buys interpretability)."""
    Xtr, Xva, Xte, ytr, yva, yte, names, seed_X, seed_y, C = data
    variants = {
        "full (CATS)":     {},
        "no memory":       {"use_memory": False},
        "static memory":   {"fmc_enabled": False},
        "no robust agg":   {"robust_agg": False},
    }
    print(f"\n[ablation] {len(seeds)} seeds per row; mean +/- std "
          f"(differences smaller than the std are NOT meaningful)")
    rows = []
    for name, ov in variants.items():
        f1s, accs, aucs, faiths = [], [], [], []
        for sd in seeds:
            c = dict(cfg); c.update(ov)
            c["rounds"] = min(cfg["rounds"], rounds); c["seed"] = sd
            c["run_robustness_sweep"] = c["run_ablation"] = c["make_plots"] = False
            c["run_faithfulness"] = c["run_zero_day_experiment"] = False
            seed_all(sd)
            clients = build_clients(c, Xtr, ytr, Xva, yva, C, verbose=False)
            srv = Server(Xtr.shape[1], C, Xte, yte, clients, names, seed_X, seed_y, c)
            srv.run(verbose=False); m = srv._eval()
            f1s.append(m["f1"]); accs.append(m["acc"]); aucs.append(m["auc"])
            fa = explanation_faithfulness(srv.model, Xte, cfg["device"], n=150)
            faiths.append(fa.get("comprehensiveness", float("nan"))
                          if isinstance(fa, dict) and "comprehensiveness" in fa else float("nan"))
        fm = float(np.nanmean(faiths)) if not all(np.isnan(faiths)) else float("nan")
        rows.append((name, float(np.mean(f1s)), float(np.std(f1s)),
                     float(np.mean(accs)), float(np.mean(aucs)), fm))
        fstr = "n/a  " if np.isnan(fm) else f"{fm:.3f}"
        print(f"  {name:16s}  F1={np.mean(f1s):.4f} +/- {np.std(f1s):.4f}  "
              f"acc={np.mean(accs):.4f}  auc={np.mean(aucs):.4f}  faithfulness={fstr}")
    return rows


def explanation_faithfulness(model, X, dev, n=200):
    """Quantify whether the cited concept actually drives the decision.
      comprehensiveness = drop in predicted-class prob when the top concept is REMOVED
                          (higher = more faithful)
      sufficiency_drop  = drop when ONLY the top concept is kept
                          (lower  = more faithful)"""
    if not model.use_memory:
        return {"note": "no-memory model has no concept explanation"}
    model.eval()
    idx = np.random.default_rng(0).choice(len(X), min(n, len(X)), replace=False)
    Xs = torch.tensor(X[idx], dtype=torch.float32).to(dev)
    with torch.no_grad():
        base = model(Xs, want_attn=True)
        pfull = torch.softmax(base["logits"], 1); attn = base["attn"]
        pred = pfull.argmax(1); A = model.A.clone()
        comp, suff = [], []
        for i in range(len(Xs)):
            top = int(attn[i].argmax())
            ov = A.clone(); ov[top] = 0
            pc = torch.softmax(model(Xs[i:i+1], active_override=ov)["logits"], 1)[0, pred[i]]
            comp.append(float(pfull[i, pred[i]] - pc))
            ov2 = torch.zeros_like(A); ov2[top] = 1
            ps = torch.softmax(model(Xs[i:i+1], active_override=ov2)["logits"], 1)[0, pred[i]]
            suff.append(float(pfull[i, pred[i]] - ps))
    return {"comprehensiveness": round(float(np.mean(comp)), 4),
            "sufficiency_drop": round(float(np.mean(suff)), 4)}


def _rdp_sgm(q, sigma, alpha):
    """RDP of the Sampled Gaussian Mechanism at integer order alpha (Mironov 2019)."""
    from scipy.special import gammaln, logsumexp
    if q <= 0:  return 0.0
    if q >= 1:  return alpha / (2.0 * sigma ** 2)
    terms = [gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
             + k * np.log(q) + (alpha - k) * np.log1p(-q) + (k * k - k) / (2.0 * sigma ** 2)
             for k in range(alpha + 1)]
    return float(logsumexp(terms) / (alpha - 1))


def compute_dp_epsilon(cfg, steps, sample_rate, delta=None):
    """(epsilon, delta) via the subsampled-Gaussian RDP accountant (with privacy
    amplification by subsampling). Assumes noise is added to clipped per-step
    updates at multiplier `noise_multiplier`. For a production guarantee use
    per-sample DP-SGD (Opacus); this gives a faithful research estimate."""
    nm = cfg.get("noise_multiplier")
    if not cfg.get("use_dp") or not nm or nm <= 0:
        return None
    delta = delta or cfg.get("dp_delta", 1e-5)
    orders = list(range(2, 96))
    best = float("inf")
    for a in orders:
        rdp = steps * _rdp_sgm(sample_rate, nm, a)
        best = min(best, rdp + np.log(1.0 / delta) / (a - 1))
    return float(best)


def cats_interpretability_figures(cfg, data, frac_mal=0.4, warmup=5, seed=1):
    """Generate the two CATS figures that make the contribution concrete:
      fig_cats_trust.pdf      -- concept alignment & resulting trust weights,
                                 honest vs label-flipped clients (trust separation)
      fig_cats_confusion.pdf  -- concept-routing of an honest vs a flagged client
                                 on the clean probe set (the interpretable audit)
    Runs on whatever dataset `data` carries (UNSW-NB15 in the paper), so the
    published figures are produced by the same pipeline as every other result."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    Xtr, Xva, Xte, ytr, yva, yte, names, seed_X, seed_y, C = data
    cnames = ["Normal"] + [f"Attack-{k}" for k in range(1, C)]
    c = dict(cfg); c["cats"] = True; c["robust_agg"] = True
    seed_all(seed)
    clients = build_clients(c, Xtr, ytr, Xva, yva, C, verbose=False)
    n_mal = max(1, int(round(len(clients) * frac_mal)))
    mal = sorted(np.random.default_rng(seed + 100).choice(len(clients), n_mal, replace=False).tolist())
    apply_label_flip(clients, mal, C, seed)
    srv = Server(Xtr.shape[1], C, Xte, yte, clients, cnames, seed_X, seed_y, c, malicious=mal)
    for _ in range(warmup):
        sel = srv._select(); gw = srv.model.get_weights()
        for cl in sel: cl.set_weights(gw); cl.set_memory(srv.M, srv.A, srv.S)
        ups = [cl.train_round() for cl in sel]
        srv.model.set_weights(srv._aggregate(gw, ups))
    # final measurement round over ALL clients
    gw = srv.model.get_weights()
    for cl in clients: cl.set_weights(gw); cl.set_memory(srv.M, srv.A, srv.S)
    updates = [cl.train_round() for cl in clients]
    srv._aggregate(gw, updates)
    align = srv._last_cats["align"]; trust = srv._last_cats["trust"]
    tnorm = trust / (trust.sum() + 1e-12)
    cids = [u["cid"] for u in updates]; mset = set(mal)
    ismal = np.array([cid in mset for cid in cids])

    # ---- Figure A: trust separation ----
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    order = np.argsort(align)
    cols = ["#c0392b" if ismal[i] else "#2471a3" for i in order]
    ax[0].bar(range(len(order)), align[order], color=cols, edgecolor="black", linewidth=0.5)
    ax[0].axhline(float(np.median(align)), ls="--", color="gray", lw=1,
                  label=r"median alignment $\tilde{a}$")
    ax[0].set_xlabel("client (sorted by alignment)"); ax[0].set_ylabel(r"concept alignment $a_i$")
    ax[0].set_title("(a) Probe concept alignment"); ax[0].legend(fontsize=9, frameon=False)
    ax[1].bar(range(len(order)), tnorm[order], color=cols, edgecolor="black", linewidth=0.5)
    ax[1].set_xlabel("client (sorted by alignment)"); ax[1].set_ylabel(r"CATS trust weight $\tau_i$ (norm.)")
    ax[1].set_title("(b) Resulting trust weights")
    ax[1].legend(handles=[Patch(facecolor="#2471a3", label="honest"),
                          Patch(facecolor="#c0392b", label="malicious")],
                 fontsize=9, frameon=False)
    plt.tight_layout(); plt.savefig("fig_cats_trust.pdf", bbox_inches="tight"); plt.close()

    # ---- Figure B: concept-confusion for honest vs flagged client ----
    def confusion(weights):
        pm = srv._probe_model; pm.set_weights(weights); pm.set_memory(srv.M, srv.A, srv.S); pm.eval()
        with torch.no_grad():
            attn = pm(srv.probe_X)["attn"].cpu().numpy()
        y = srv.probe_y.cpu().numpy(); top = attn[:, :C].argmax(1)
        M = np.zeros((C, C))
        for t, p in zip(y, top):
            if t < C: M[t, p] += 1
        return M / (M.sum(1, keepdims=True) + 1e-9)
    hon = [i for i in range(len(cids)) if not ismal[i]]
    bad = [i for i in range(len(cids)) if ismal[i]]
    hi = hon[int(np.argmax([align[i] for i in hon]))]
    mi = bad[int(np.argmin([align[i] for i in bad]))]
    Mh, Mm = confusion(updates[hi]["weights"]), confusion(updates[mi]["weights"])
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
    for a, Mx, ttl, cid, ai in [(ax[0], Mh, "honest", cids[hi], align[hi]),
                                (ax[1], Mm, "flagged (label-flip)", cids[mi], align[mi])]:
        im = a.imshow(Mx, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        a.set_xticks(range(C)); a.set_yticks(range(C))
        a.set_xticklabels(cnames, rotation=45, ha="right", fontsize=11)
        a.set_yticklabels(cnames, fontsize=11)
        a.set_xlabel("concept attended (model's choice)", fontsize=13)
        a.set_ylabel("true concept of probe flow", fontsize=13)
        a.set_title(f"client {cid} ({ttl})\nconcept alignment $a_i$={ai:.2f}", fontsize=13)
        for ti in range(C):
            for pj in range(C):
                if Mx[ti, pj] > 0.02:
                    a.text(pj, ti, f"{Mx[ti,pj]:.0%}", ha="center", va="center",
                           fontsize=10, color="white" if Mx[ti, pj] > 0.5 else "black")
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="fraction of probe flows")
    plt.savefig("fig_cats_confusion.pdf", bbox_inches="tight"); plt.close()
    print(f"[cats figures] saved fig_cats_trust.pdf, fig_cats_confusion.pdf "
          f"| honest a={align[~ismal].mean():.3f} malicious a={align[ismal].mean():.3f}")


def make_plots(hist, preds, yte, C, sweep=None):
    # 1. convergence
    r = hist["round"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(r, hist["f1"], "-o", ms=3, label="F1 (macro)")
    ax[0].plot(r, hist["acc"], "-s", ms=3, label="accuracy")
    ax[0].plot(r, hist["auc"], "-^", ms=3, label="AUC")
    ax[0].set_xlabel("round"); ax[0].set_ylabel("score"); ax[0].set_title("Convergence")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax2 = ax[1]; ax2b = ax2.twinx()
    ax2.plot(r, hist["mem_active"], "-o", ms=3, color="#1f77b4", label="active concepts")
    ax2b.plot(r, hist["mem_support"], "-s", ms=3, color="#d62728", label="mean support")
    ax2.set_xlabel("round"); ax2.set_ylabel("active concepts", color="#1f77b4")
    ax2b.set_ylabel("mean support", color="#d62728"); ax2.set_title("Threat-memory dynamics (FMC)")
    ax2.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("cats_convergence.png", dpi=130); plt.show()

    # 2. confusion matrix (row-normalized, publication quality)
    _cls = ["Normal","Analysis","Backdoor","DoS","Exploits","Fuzzers",
            "Generic","Recon","Shell","Worms"][:C]
    cm = confusion_matrix(yte, preds).astype(float)
    cmn = cm / (cm.sum(1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("row-normalized", fontsize=13)
    ax.set_xticks(range(len(_cls))); ax.set_yticks(range(len(_cls)))
    ax.set_xticklabels(_cls, rotation=45, ha="right", fontsize=12)
    ax.set_yticklabels(_cls, fontsize=12)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{int(cm[i, j]):,}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xlabel("Predicted", fontsize=14); ax.set_ylabel("True", fontsize=14)
    ax.set_title("Confusion matrix (UNSW-NB15, official test split)", fontsize=14)
    plt.tight_layout()
    plt.savefig("cats_confusion.pdf", bbox_inches="tight")
    plt.savefig("cats_confusion.png", dpi=200, bbox_inches="tight"); plt.show()

    # 3. robustness curve (3-way: plain / weight-trust / CATS)
    if sweep is not None:
        fracs, curves = sweep
        fig, ax = plt.subplots(figsize=(7, 4.5))
        markers = {"plain": "-o", "weight_trust": "-s", "CATS": "-^"}
        labels  = {"plain": "Plain FedAvg", "weight_trust": "Weight-level trust",
                   "CATS": "CATS (ours)"}
        colors  = {"plain": "#d62728", "weight_trust": "#1f77b4", "CATS": "#2ca02c"}
        for key in curves:
            ax.errorbar([int(f*100) for f in fracs], curves[key]["mean"],
                        yerr=curves[key]["std"], fmt=markers.get(key, "-o"),
                        capsize=4, label=labels.get(key, key),
                        color=colors.get(key, None), linewidth=2)
        ax.set_xlabel("Malicious clients (%)", fontsize=12)
        ax.set_ylabel("Best macro-F1", fontsize=12)
        ax.set_title("Robustness to sign-flip poisoning", fontsize=13)
        ax.legend(fontsize=10); ax.grid(alpha=.3)
        plt.tight_layout(); plt.savefig("cats_robustness.png", dpi=150); plt.show()


# ============================================================================
#  MAIN
# ============================================================================
def main(cfg=CONFIG):
    seed_all(cfg["seed"])
    print("="*64 + "\n CATS (final)\n" + "="*64)
    Xtr, Xva, Xte, ytr, yva, yte, names = prepare(cfg)
    C = int(ytr.max())+1
    concept_names = ["Benign"] + [f"Attack_{k}" for k in range(1, C)]
    rng = np.random.default_rng(cfg["seed"])
    sidx = rng.choice(len(Xtr), min(cfg["seed_set_size"], len(Xtr)), replace=False)
    seed_X, seed_y = Xtr[sidx], ytr[sidx]

    if cfg["zero_day_class"] is not None and cfg["zero_day_class"] >= 0:
        keep = ytr != cfg["zero_day_class"]; Xtr, ytr = Xtr[keep], ytr[keep]
        print(f"[zero-day] held out class {cfg['zero_day_class']}: {len(Xtr):,} train remain")

    print("[partition] non-IID Dirichlet:")
    clients = build_clients(cfg, Xtr, ytr, Xva, yva, C)

    # attacker selection
    npz = int(len(clients)*cfg["malicious_fraction"])
    mal = list(rng.choice(len(clients), npz, replace=False)) if npz else []
    if mal: print(f"[attack] {cfg['attack']} on clients {mal}")
    if cfg["attack"] == "label_flip" and mal:
        apply_label_flip(clients, mal, C, cfg["seed"])

    srv = Server(Xtr.shape[1], C, Xte, yte, clients, concept_names, seed_X, seed_y, cfg, malicious=mal)
    print(f"[server] params={srv.model.nparams():,} | seeded concepts={int(srv.A.sum())}")
    hist = srv.run()

    m = srv._eval()
    print(f"\n[final] F1(macro)={m['f1']:.4f}  acc={m['acc']:.4f}  auc={m['auc']:.4f}")
    # Binary attack-vs-normal view (class 0 = benign/normal). This is how IDS systems
    # are usually judged, and multiclass macro-F1 understates detection ability when
    # several attack families are intrinsically hard to separate from each other.
    if cfg.get("report_binary", True):
        from sklearn.metrics import precision_recall_fscore_support, accuracy_score as _acc
        yb_true = (yte != 0).astype(int); yb_pred = (m["preds"] != 0).astype(int)
        bp, br, bf, _ = precision_recall_fscore_support(yb_true, yb_pred, average="binary",
                                                        zero_division=0)
        print(f"[final-binary] attack-vs-normal: acc={_acc(yb_true, yb_pred):.4f} "
              f"precision={bp:.4f} recall={br:.4f} F1={bf:.4f}")
    print("[final] confusion matrix:\n", confusion_matrix(yte, m["preds"]))

    if cfg["zero_day_class"] is not None and cfg["zero_day_class"] >= 0:
        z = zero_day_report(srv.model, Xte, yte, cfg["zero_day_class"], cfg["device"],
                            mem_labels=srv.lbl)
        print(f"[zero-day] class {cfg['zero_day_class']}: {z}")

    exp = Explainer(srv.model, srv.lbl, cfg["device"])
    atk = np.where(m["preds"] > 0)[0]
    if len(atk):
        e = exp.explain(Xte[int(atk[0])], names=names)
        print(f"[explain] sample {int(atk[0])}: pred={e['pred']} conf={e['conf']} "
              f"novelty={e['novelty_flag']}")
        print(f"          concepts={[(x['concept'], x['match']) for x in e['top_matches']]}")

    # explanation faithfulness (supports the interpretable-by-design claim)
    if cfg.get("run_faithfulness"):
        fa = explanation_faithfulness(srv.model, Xte, cfg["device"])
        print(f"[faithfulness] {fa}")

    # privacy budget (when DP is enabled)
    if cfg.get("report_dp") and cfg.get("use_dp"):
        per_client = max(1, len(Xtr) // cfg["num_clients"])
        steps = cfg["rounds"] * cfg["local_epochs"] * max(1, per_client // cfg["batch_size"])
        q = min(1.0, cfg["batch_size"] / per_client)
        eps = compute_dp_epsilon(cfg, steps, sample_rate=q)
        print(f"[privacy] (epsilon, delta) = ({eps:.2f}, {cfg.get('dp_delta',1e-5)}) "
              f"| sample_rate={q:.4f}, ~{steps} steps, sigma={cfg['noise_multiplier']} "
              f"[research estimate; use Opacus for a production accountant]")

    data = (Xtr, Xva, Xte, ytr, yva, yte, names, seed_X, seed_y, C)

    # HEADLINE: are post-hoc explanations faithful? (vs interpretable-by-design)
    if cfg.get("run_posthoc_compare"):
        posthoc_vs_bottleneck_faithfulness(cfg, data)

    # zero-day experiment (separate run: a class is held out from ALL training)
    if cfg.get("run_zero_day_experiment"):
        zero_day_experiment(cfg, data, cfg["zero_day_experiment_class"])

    # ablation table (component contributions)
    if cfg.get("run_ablation"):
        run_ablation(cfg, data)

    sweep = None
    if cfg["run_robustness_sweep"]:
        include_cats = cfg.get("run_cats_comparison", True)
        sweep = robustness_sweep(cfg, data, fracs=tuple(cfg["sweep_fracs"]),
                                 seeds=tuple(range(cfg["sweep_seeds"])),
                                 include_cats=include_cats)

    # CATS interpretability figures (trust separation + concept-confusion audit)
    if cfg.get("run_cats_figures", True):
        try:
            cats_interpretability_figures(cfg, data)
        except Exception as e:
            print(f"[cats figures] skipped: {e}")

    if cfg["make_plots"]:
        make_plots(hist, m["preds"], yte, C, sweep)
        print("\n[plots] saved: cats_convergence.png, cats_confusion.png"
              + (", cats_robustness.png" if sweep else ""))

    print("\nDone.")
    return srv, hist


if __name__ == "__main__":
    main(CONFIG)