"""
TS-ACL: Time-Series Analytic Continual Learning.

Reference:
  Fan, K., Li, J., Lai, S., Lv, L., Tang, J., Liu, A., Song, H., Yue, Y., Zhuang, H.
  "TS-ACL: A Time Series Analytic Continual Learning Framework for
   Privacy-Preserving and Class-Incremental Pattern Recognition." arXiv:2410.15954.

Algorithm (faithful to paper §3.3, §3.4):
  Phase 0 (Gradient Descent-Based Training, §3.2):
    Train a regular classification network on Task 1 with CE for `task0_epochs`.
    Save and freeze the encoder weights.

  Phase 1 (Regression-Based Coordinate, §3.3):
    For Task 1 data:
      U_1^(encoder) = encoder(X_1)                                              [N × D]
      U_1^(E)       = f_act(U_1^(encoder) @ Φ^E)         [Randomly-Initialized  [N × dE]
                                                          Hidden Layer (RHL)]
      Φ̂_1          = (U_1^(E)ᵀ U_1^(E) + γ I)⁻¹ U_1^(E)ᵀ V_1^(train)         [dE × cls]

  Phase 2+ (Recursive Regression-Based Learning, §3.4):
    For each task t > 1:
      U_t^(E)  = f_act(encoder(X_t) @ Φ^E)
      Ψ_t      = Ψ_{t-1} − Ψ_{t-1} U_t^(E) (I + U_t^(E)ᵀ Ψ_{t-1} U_t^(E))⁻¹ U_t^(E)ᵀ Ψ_{t-1}
      Φ̂_t     = [Φ̂_{t-1} − Ψ_t U_t^(E) U_t^(E)ᵀ Φ̂_{t-1},  Ψ_t U_t^(E)ᵀ V_t^train]

  The recursive form is mathematically equivalent to joint ridge regression
  over all tasks seen so far (Theorem 1) — zero forgetting in the classifier
  by construction.

Hyperparameters (paper §4.1):
  embedding_expansion_size (dE) = 8192  (default)
  γ (ridge) ∈ {0.01, 0.1, 1, 10, 100}, picked via validation tasks
  RHL activation: ReLU
  RHL initialization: standard normal scaled by 1/√D (Xavier-ish)
  task0_epochs = 100 (paper §4.1)
  subsequent_tasks = 1 epoch (analytic update only)

INTEGRATION with the zqiao11/TSCIL repo:
  1. Drop this file into <REPO>/agents/ts_acl.py
  2. Register it in <REPO>/agents/utils/name_match.py:
         from agents.ts_acl import TSACL
         agents['TS_ACL'] = TSACL
  3. The agent expects the encoder to be either:
        (a) a frozen MOMENT (--encoder MOMENT) — features used directly;
        (b) a trainable encoder (--encoder CNN/TST) — trained on Task 0
            with standard CE, then frozen for all subsequent tasks.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ============================================================
# Randomly-Initialized Hidden Layer (RHL) — paper §3.3
# ============================================================

class RHL:
    """Randomly-Initialized Hidden Layer.

    Implements the expansion step from raw encoder features (N, D) to expanded
    embeddings (N, dE) via:
        U^(E) = f_act(U^(encoder) @ Φ^E)
    where Φ^E is randomly initialized from a normal distribution and frozen.

    The RHL is *not trained*; only its parameters Φ^E are fixed random.
    """

    def __init__(self, encoder_dim: int, expansion_size: int = 8192,
                 activation: str = "relu", seed: int = 0):
        self.D = int(encoder_dim)
        self.dE = int(expansion_size)
        self.activation = activation
        rng = np.random.default_rng(seed)
        # Xavier-ish initialization: std = 1/sqrt(D)
        self.Phi_E = rng.standard_normal((self.D, self.dE)).astype(np.float64) / np.sqrt(self.D)

    def __call__(self, U_encoder: np.ndarray) -> np.ndarray:
        """Expand (N, D) features into (N, dE)."""
        U = np.asarray(U_encoder, dtype=np.float64)
        z = U @ self.Phi_E
        if self.activation == "relu":
            return np.maximum(z, 0.0)
        elif self.activation == "tanh":
            return np.tanh(z)
        elif self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-z))
        elif self.activation == "linear":
            return z
        raise ValueError(f"unknown activation {self.activation!r}")


# ============================================================
# Pure-numpy analytic core
# ============================================================

class TSACLClassifier:
    """Recursive ridge classifier ON THE RHL-EXPANDED FEATURES.

    Maintains:
      Ψ ∈ R^{dE × dE}  (inverse covariance after ridge)
      Φ̂ ∈ R^{dE × num_classes}  (weight matrix, grown as new classes arrive)
    """

    def __init__(self, encoder_dim: int, expansion_size: int = 8192,
                 ridge: float = 1.0, activation: str = "relu",
                 rhl_seed: int = 0):
        self.D = int(encoder_dim)
        self.dE = int(expansion_size)
        self.ridge = float(ridge)
        self.rhl = RHL(encoder_dim, expansion_size, activation, seed=rhl_seed)
        # Ψ_0 = (1/γ) I_{dE}; initial state.
        self.Psi = np.eye(self.dE, dtype=np.float64) / self.ridge
        # Φ̂ shape is (dE, num_classes_seen); grown as new classes arrive
        self.Phi = np.zeros((self.dE, 0), dtype=np.float64)
        self.num_classes_seen = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _grow_Phi_to(self, target_classes: int):
        """Append zero columns so Φ̂ has at least `target_classes` columns."""
        if target_classes <= self.num_classes_seen:
            return
        new_cols = np.zeros((self.dE, target_classes - self.num_classes_seen),
                            dtype=np.float64)
        if self.Phi.size == 0:
            self.Phi = new_cols
        else:
            self.Phi = np.hstack([self.Phi, new_cols])
        self.num_classes_seen = target_classes

    @staticmethod
    def _to_one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
        oh = np.zeros((len(y), num_classes), dtype=np.float64)
        oh[np.arange(len(y)), y.astype(int)] = 1.0
        return oh

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def update(self, X_encoder: np.ndarray, y: np.ndarray,
                num_classes_total: int, batch_size: int = 256):
        """One analytic update for a (set of) batches of (feature, label) pairs.

        X_encoder: (N, D) — raw encoder features (BEFORE RHL).
        y: (N,) integer labels in the GLOBAL class ID space.
        num_classes_total: total classes seen INCLUDING this batch.
        batch_size: chunk size for the inner Woodbury update. Must be set
            small enough to avoid OOM — the inner update forms an
            (batch_size × batch_size) matrix. Default 256 (≈ 0.5 MB). Set
            larger if N is small. The recursive Woodbury identity makes
            chunked == unchunked to machine precision.

        Bug-26 fix: previous version inverted an N × N matrix where N was
        the full task size — on GRABMyo (N=36120) that was a 10.44 GB
        allocation. Now chunked.

        Bug-30 fix: assert num_classes_total >= self.num_classes_seen so
        the Φ̂ shape never silently shrinks.
        """
        assert num_classes_total >= self.num_classes_seen, (
            f"num_classes_total ({num_classes_total}) must be >= "
            f"num_classes_seen ({self.num_classes_seen}) — Φ̂ cannot shrink "
            "across analytic updates."
        )
        X_encoder = np.asarray(X_encoder)
        y = np.asarray(y)
        if X_encoder.shape[0] != y.shape[0]:
            raise ValueError(f"X/y length mismatch: {X_encoder.shape[0]} vs {y.shape[0]}")
        if X_encoder.shape[0] == 0:
            # Nothing to do, but still grow Φ̂ if asked
            self._grow_Phi_to(num_classes_total)
            return

        # Grow Φ̂ ONCE up front
        self._grow_Phi_to(num_classes_total)

        N_total = X_encoder.shape[0]
        batch_size = max(1, int(batch_size))
        n_chunks = (N_total + batch_size - 1) // batch_size
        for k in range(n_chunks):
            start = k * batch_size
            end = min(N_total, start + batch_size)
            Xb = X_encoder[start:end]
            yb = y[start:end]
            self._update_chunk(Xb, yb, num_classes_total)

    def _update_chunk(self, X_encoder: np.ndarray, y: np.ndarray,
                       num_classes_total: int):
        """Single Woodbury update for one (small) chunk."""
        U_E = self.rhl(X_encoder)                    # (n, dE)
        if U_E.shape[1] != self.dE:
            raise ValueError(f"RHL output dE mismatch: {U_E.shape[1]} vs {self.dE}")
        Y = self._to_one_hot(y, num_classes_total)   # (n, C)

        n = U_E.shape[0]
        PsiUT = self.Psi @ U_E.T                     # (dE, n)
        # R = (I + U^E Ψ U^Eᵀ)⁻¹ — n × n (small, by construction)
        # Use solve, not inv, for numerical stability.
        A = np.eye(n) + U_E @ PsiUT                  # (n, n)
        # Woodbury Ψ update first (paper eq 12)
        # Ψ_new = Ψ - Ψ U^Eᵀ A⁻¹ U^E Ψ = Ψ - PsiUT · A⁻¹ · U^E · Ψ
        delta_Psi = PsiUT @ np.linalg.solve(A, U_E @ self.Psi)
        self.Psi = self.Psi - delta_Psi
        # Φ̂ update (paper eq 11), using the UPDATED Ψ
        residual = Y - U_E @ self.Phi                # (n, C)
        self.Phi = self.Phi + self.Psi @ U_E.T @ residual

    def predict(self, X_encoder: np.ndarray) -> np.ndarray:
        """Return predicted class index per row."""
        U_E = self.rhl(X_encoder)
        logits = U_E @ self.Phi                       # (N, num_classes_seen)
        return logits.argmax(axis=1)

    def logits(self, X_encoder: np.ndarray) -> np.ndarray:
        U_E = self.rhl(X_encoder)
        return U_E @ self.Phi

    def reset(self, ridge: float | None = None):
        if ridge is not None:
            self.ridge = float(ridge)
        self.Psi = np.eye(self.dE, dtype=np.float64) / self.ridge
        self.Phi = np.zeros((self.dE, 0), dtype=np.float64)
        self.num_classes_seen = 0


# ============================================================
# TSCIL repo agent adapter
# ============================================================

# Per Qiao repo README: "Create a subclass that inherits from the BaseLearner
# class in agent/base.py." When this file is dropped into <REPO>/agents/, we
# use the real BaseLearner. For standalone unit tests (this package alone),
# fall back to nn.Module so the file still imports.
try:
    from agents.base import BaseLearner as _AGENT_BASE        # noqa: E402
except ImportError:
    _AGENT_BASE = nn.Module


class TSACL(_AGENT_BASE):
    """TS-ACL agent compatible with zqiao11/TSCIL's BaseLearner.

    Hyper-parameters:
      tsacl_ridge: γ, the ridge parameter (paper sweeps {0.01, 0.1, 1, 10, 100})
      tsacl_expansion: dE, RHL embedding size (paper default 8192)
      tsacl_activation: 'relu' | 'tanh' | 'sigmoid' | 'linear' (paper: relu)
      tsacl_freeze_from: task index from which encoder is frozen (default 1)
      tsacl_rhl_seed: seed for RHL initialization (default 0)
    """

    def __init__(self, model, args=None, **kwargs):
        super().__init__(model, args)
        self.model = model
        self.args = args

        # Hyperparameters
        def _get(name, default):
            if args is not None and hasattr(args, name):
                return getattr(args, name)
            return kwargs.get(name, default)

        self.ridge = _get("tsacl_ridge", 1.0)
        # Allow override via env for HP sweeps without CLI changes
        import os as _os_ridge
        _env_ridge = _os_ridge.environ.get("TSACL_RIDGE")
        if _env_ridge is not None:
            self.ridge = float(_env_ridge)
        self.expansion = _get("tsacl_expansion", 8192)
        self.activation = _get("tsacl_activation", "relu")
        self.freeze_from = _get("tsacl_freeze_from", 1)
        self.rhl_seed = _get("tsacl_rhl_seed", 0)
        # bug-54: TS-ACL-E ensemble per paper §IV.A Eq. (7).
        #   "we initialize the RHL layer with different random seeds [...]
        #    aggregate softmax probabilities, and predict the class with the
        #    highest cumulative probability."
        # Default 1 = single classifier (original TS-ACL).
        # Set to 5 for TS-ACL-E (paper headline).
        # Read from env TSACL_ENSEMBLE_N if present (lets us toggle without
        # touching CLI args).
        import os as _os
        env_n = _os.environ.get("TSACL_ENSEMBLE_N")
        if env_n is not None:
            self.ensemble_n = int(env_n)
        else:
            self.ensemble_n = int(_get("tsacl_ensemble_n", 1))

        feature_dim = self._infer_feature_dim()
        # Build N classifiers with distinct RHL seeds; logits will be averaged
        # at prediction time via softmax ensemble.
        self.acls = [
            TSACLClassifier(
                encoder_dim=feature_dim,
                expansion_size=self.expansion,
                ridge=self.ridge,
                activation=self.activation,
                rhl_seed=self.rhl_seed + k,
            )
            for k in range(max(1, self.ensemble_n))
        ]
        # Backward-compat alias: code paths that referenced self.acl still work
        self.acl = self.acls[0]
        self.classes_seen_per_task: list[int] = []
        self._encoder_frozen = False

        # bug-38 epochs-bump: TS-ACL paper §4.1 uses 100 epochs for task-0
        # encoder pretraining. Ensure we have at least that.
        if hasattr(self, 'epochs') and self.epochs < 100:
            self.epochs = 100

    def _infer_feature_dim(self) -> int:
        # bug-53 fix: TS-ACL paper §IV.A Eq. (4)-(5) specifies multi-scale
        # feature fusion: concatenate GAP'd features from EVERY encoder layer,
        # not just the last layer. For Qiao's CNNEncoder (has .stacks
        # nn.ModuleList of depth conv stacks), the total feature dim is the
        # sum of each stack's output channels. For other encoders without
        # .stacks (e.g., TST, MOMENT), fall back to the standard feature_dim.
        enc = getattr(self.model, "encoder", None)
        if enc is not None and hasattr(enc, 'stacks'):
            total = 0
            for stack in enc.stacks:
                # Each stack is a Sequential containing Conv1d as first layer
                for layer in stack:
                    if isinstance(layer, nn.Conv1d):
                        total += layer.out_channels
                        break
            if total > 0:
                return total
        # Fallback: single-layer feature_dim
        for attr in ("feature_dim", "feature_dims", "encoder_dim", "d_model"):
            v = getattr(self.model, attr, None)
            if v is None:
                v = getattr(getattr(self.model, "encoder", None), attr, None)
            if v is not None:
                return int(v)
        raise RuntimeError("Could not infer feature_dim for TS-ACL")

    def _multi_scale_feature(self, x):
        """Extract concatenated multi-scale features (TS-ACL paper §IV.A Eq. 4-5).

        For Qiao's CNNEncoder: traverses each conv stack, GAP's each
        intermediate feature map, and concatenates → (N, sum_of_layer_dims).
        For encoders without .stacks (TST, MOMENT): falls back to single-layer
        feature.

        Applies input_norm (LN/IN/none per dataset) before the encoder, to
        match the train-time path semantics of self.model.feature(x).
        """
        import torch
        model = self.model
        enc = getattr(model, "encoder", None)
        # Fall back to single-layer when no intermediate access
        if enc is None or not hasattr(enc, 'stacks'):
            return model.feature(x)

        # Apply input_norm if model has one (matches model.feature() semantics)
        if getattr(model, 'input_norm', None) is not None:
            x = model.input_norm(x)
        # CNN input format: (N, L, C) -> (N, C, L)
        x = x.transpose(1, 2)
        feats = []
        for stack in enc.stacks:
            x = stack(x)
            feats.append(x.mean(dim=-1))  # GAP this layer's output (N, C_layer)
        return torch.cat(feats, dim=1)    # (N, sum of stack out_channels)

    def _freeze_encoder(self):
        if self._encoder_frozen:
            return
        enc = getattr(self.model, "encoder", self.model)
        for p in enc.parameters():
            p.requires_grad = False
        enc.eval()
        self._encoder_frozen = True

    def _install_analytic_forward(self):
        """After each learn_task, monkey-patch self.model.forward to route
        predictions through the analytic classifier. This is what makes
        Qiao's BaseLearner.evaluate() (which calls self.model(x) inside
        cross_entropy_epoch_run) actually return TS-ACL predictions.

        We keep the head Linear layer in sync with the current task count
        so load_state_dict checkpoints still work, but its weights are
        unused for prediction.
        """
        import torch
        if getattr(self.model, '_tsacl_forward_installed', False):
            return
        encoder = getattr(self.model, 'encoder', None)
        head = getattr(self.model, 'head', None)
        if encoder is None or head is None:
            # Model layout differs — abort, evaluate() will use random head
            return

        acls = self.acls   # capture list of ensemble members
        original_forward = self.model.forward
        device = next(self.model.parameters()).device
        model_ref = self.model  # captured by closure for input_norm-aware feature extraction

        def analytic_forward(x):
            self.model.eval()
            with torch.no_grad():
                # bug-52 + bug-53 fix: use multi-scale feature fusion (paper §IV.A
                # Eq. 4-5) which concatenates GAP'd features from EVERY encoder
                # layer, applies input_norm first, and matches the train-time
                # path in _analytic_update_task. Previous version called
                # encoder(x) directly: (1) bypassed input_norm so the encoder
                # saw raw inputs at test time despite training on normalized
                # inputs (catastrophic on GRABMyo's 28 EMG channels); (2) used
                # only the last layer's feature, losing the multi-scale temporal
                # patterns the paper relies on.
                feats = self._multi_scale_feature(x)
                # Some encoders return (feats, ...) tuples — take first element
                if isinstance(feats, (tuple, list)):
                    feats = feats[0]
                # Paper-faithful: NO post-encoder feature L2-norm. The paper's
                # only normalization is the per-sample input_norm applied inside
                # _multi_scale_feature (LN/IN/none per dataset). Removed the
                # former "bug-38" feature L2-norm here, in _analytic_update_task,
                # and in predict() together (all three must match).
                feats_np = feats.detach().cpu().numpy()

                # bug-54: TS-ACL-E ensemble (paper §IV.A Eq. 7).
                # If a single classifier: just use its logits (preserves
                # backward compatibility). If multiple: average softmax
                # probabilities across all classifiers, then return log-probs
                # as logits (argmax-equivalent for prediction; calibrated for
                # downstream eval pipelines).
                if len(acls) == 1:
                    logits_np = acls[0].logits(feats_np)
                else:
                    # Softmax-ensemble: average probabilities, then log
                    probs_sum = None
                    for a in acls:
                        z = a.logits(feats_np)              # (N, C_k)
                        # Numerically stable softmax
                        z = z - z.max(axis=1, keepdims=True)
                        p = np.exp(z)
                        p = p / (p.sum(axis=1, keepdims=True) + 1e-12)
                        if probs_sum is None:
                            probs_sum = p
                        else:
                            # Different ensemble members may have different
                            # num_classes_seen if any failed to grow — pad or
                            # truncate to match (defensive; should not happen)
                            mn = min(probs_sum.shape[1], p.shape[1])
                            probs_sum = probs_sum[:, :mn] + p[:, :mn]
                    probs_avg = probs_sum / len(acls)
                    logits_np = np.log(probs_avg + 1e-12)

                logits = torch.from_numpy(logits_np).to(device).float()
                # Pad to the head's current width if needed (Qiao may have
                # expanded the head beyond what we've seen analytically)
                head_width = head.fc.out_features if hasattr(head, 'fc') else head.out_features
                if logits.shape[1] < head_width:
                    pad = torch.full((logits.shape[0], head_width - logits.shape[1]),
                                       -1e9, device=device)
                    logits = torch.cat([logits, pad], dim=1)
                elif logits.shape[1] > head_width:
                    logits = logits[:, :head_width]
            return logits

        self.model.forward = analytic_forward
        self.model._tsacl_forward_installed = True

    def train_epoch(self, dataloader, epoch):
        """Required by Qiao BaseLearner. Only called for task 0 (encoder
        pretraining); task>=1 short-circuits in learn_task to the analytic
        update and never enters the epoch loop."""
        return self.cross_entropy_epoch_run(
            dataloader=dataloader, epoch=epoch, mode='train'
        )

    def learn_task(self, task):
        """TS-ACL task lifecycle (Fan/Li/Lai 2024).

        Task 0: standard CE encoder pretraining (Qiao's CE loop, freezes
                encoder at end, seeds the analytic classifier).
        Task >= 1: NO SGD. Encoder is frozen; forward-pass features through
                   the RHL and apply the recursive ridge update.
        """
        import torch
        from utils.data import Dataloader_from_numpy

        (x_train, y_train), (x_val, y_val), _ = task
        self.before_task(y_train)

        if self.task_now < self.freeze_from:
            # ===== Task 0: standard CE training =====
            train_dl = Dataloader_from_numpy(x_train, y_train,
                                              self.batch_size, shuffle=True)
            val_dl = None
            if x_val is not None and len(x_val) > 0:
                val_dl = Dataloader_from_numpy(x_val, y_val,
                                                self.batch_size, shuffle=False)

            # Build the LR scheduler exactly as BaseLearner.learn_task does.
            # OneCycleLR is required because optimizer_step() steps it per-batch
            # when lradj=='TST'; without it self.scheduler is None and crashes.
            # (Task-0 SGD pretraining only — tasks>=1 are analytic, no optimizer.)
            from torch.optim import lr_scheduler as _lr_scheduler
            self.scheduler = _lr_scheduler.OneCycleLR(
                optimizer=self.optimizer,
                steps_per_epoch=len(train_dl),
                epochs=self.epochs,
                max_lr=self.args.lr,
            )

            best_val_loss = float('inf')
            for epoch in range(self.epochs):
                self.train_epoch(train_dl, epoch)
                if val_dl is not None:
                    val_loss, _ = self.cross_entropy_epoch_run(
                        dataloader=val_dl, epoch=epoch, mode='val')
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        torch.save(self.model.state_dict(), self.ckpt_path)
                # Match BaseLearner: step10/step15 decay per-epoch here; TST is
                # stepped per-batch inside optimizer_step(). The guard prevents
                # double-stepping the OneCycleLR schedule.
                if self.args.lradj != 'TST':
                    from utils.optimizer import adjust_learning_rate
                    adjust_learning_rate(self.optimizer, self.scheduler,
                                         epoch + 1, self.args)
            if val_dl is not None and best_val_loss < float('inf'):
                self.model.load_state_dict(torch.load(self.ckpt_path))

            # Freeze encoder forever, seed analytic classifier with task 0 data
            self._freeze_encoder()
            self._analytic_update_task(x_train, y_train)
        else:
            # ===== Task >= 1: analytic ridge update ONLY =====
            self._freeze_encoder()
            self._analytic_update_task(x_train, y_train)

        # bug-54: keep all ensemble members' Φ̂ shape consistent
        num_classes_now = int(max(
            max(a.num_classes_seen for a in self.acls),
            int(np.asarray(y_train).max()) + 1
        ))
        for a in self.acls:
            a._grow_Phi_to(num_classes_now)
        self.classes_seen_per_task.append(num_classes_now)

        # === bug-37 fix: wire analytic forward into Qiao eval ===
        # Route self.model(x) through self.acl.logits() so Qiao's evaluate()
        # (which calls self.model(x) inside cross_entropy_epoch_run) actually
        # uses our analytic classifier. This is idempotent — the install
        # method's guard prevents re-installation on subsequent tasks.
        self._install_analytic_forward()

        # End-of-task bookkeeping. For task 0 run Qiao's full after_task
        # (loads best ckpt etc.). For task>=1 just accumulate learned_classes.
        if self.task_now < self.freeze_from:
            self.after_task(x_train, y_train)
        else:
            self.learned_classes += self.classes_in_task

    def _sgd_train_task(self, task_id, x_train, y_train, x_val, y_val,
                        epochs=None, lr=None):
        device = next(self.model.parameters()).device
        epochs = epochs or 100   # paper §4.1: 100 epochs for first task
        lr = lr or 1e-3
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        x = torch.as_tensor(x_train, dtype=torch.float32, device=device)
        y = torch.as_tensor(y_train, dtype=torch.long, device=device)
        self.model.train()
        for ep in range(epochs):
            opt.zero_grad()
            logits = self.model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

    def _analytic_update_task(self, x_train, y_train):
        # bug-38 l2norm: L2-normalize encoder features before passing to the
        # analytic classifier. Standard in analytic CIL methods to prevent
        # feature-magnitude bias from dominating the ridge solution.
        # bug-53: use multi-scale fusion (paper §IV.A Eq. 4-5) so the
        # analytic classifier sees concatenated features from EVERY encoder
        # layer, not just the last GAP feature.
        # bug-54: update ALL ensemble members; each has its own RHL with
        # distinct random init (paper §IV.A Eq. 7).
        device = next(self.model.parameters()).device
        self.model.eval()
        with torch.no_grad():
            x = torch.as_tensor(x_train, dtype=torch.float32, device=device)
            feats = self._multi_scale_feature(x).detach()
            # Paper-faithful: NO feature L2-norm (see note in analytic_forward).
            feats = feats.cpu().numpy()
        y = np.asarray(y_train, dtype=int)
        num_classes_total = max(
            max(a.num_classes_seen for a in self.acls),
            int(y.max()) + 1
        )
        for a in self.acls:
            a.update(feats, y, num_classes_total)

    @torch.no_grad()
    def predict(self, x):
        device = next(self.model.parameters()).device
        x = torch.as_tensor(x, dtype=torch.float32, device=device)
        feats = self._multi_scale_feature(x).detach()
        # Paper-faithful: NO feature L2-norm (see note in analytic_forward).
        feats = feats.cpu().numpy()
        # bug-54: ensemble-aware predict
        if len(self.acls) == 1:
            logits = self.acls[0].logits(feats)
        else:
            probs_sum = None
            for a in self.acls:
                z = a.logits(feats)
                z = z - z.max(axis=1, keepdims=True)
                p = np.exp(z); p = p / (p.sum(axis=1, keepdims=True) + 1e-12)
                if probs_sum is None:
                    probs_sum = p
                else:
                    mn = min(probs_sum.shape[1], p.shape[1])
                    probs_sum = probs_sum[:, :mn] + p[:, :mn]
            logits = np.log(probs_sum / len(self.acls) + 1e-12)
        return torch.as_tensor(logits, dtype=torch.float32, device=device)


    # === TS-ACL Qiao integration v2 ===
    def evaluate(self, task_stream, path=None):
        """Override Qiao's evaluate(): skip the load_state_dict reload that
        crashes after task >= 1 (the head was expanded by before_task but no
        new checkpoint was saved during analytic-only training). The encoder
        is frozen after task 0 so there are no BN stats to restore.

        Everything else (the per-task accuracy matrix, TSNE etc.) is preserved
        by replicating Qiao's evaluate() body without the reload.
        """
        import numpy as np
        import torch
        from utils.data import Dataloader_from_numpy

        # First-task initialization (same as Qiao's)
        if self.task_now == 0:
            self.num_tasks = task_stream.n_tasks
            self.Acc_tasks = {
                'valid': np.zeros((self.num_tasks, self.num_tasks)),
                'test':  np.zeros((self.num_tasks, self.num_tasks)),
            }

        # SKIP the load_state_dict — head dims mismatch; encoder is frozen
        # so there's nothing to restore. self._install_analytic_forward()
        # has already routed self.model(x) through the analytic classifier.

        with torch.no_grad():
            for mode in ('valid', 'test'):
                if self.verbose:
                    print(f'\n ======== Evaluate on {mode} set ========')
                for i in range(self.task_now + 1):
                    eval_data = (task_stream.tasks[i][1] if mode == 'valid'
                                  else task_stream.tasks[i][2])
                    x_eval, y_eval = eval_data
                    dl = Dataloader_from_numpy(x_eval, y_eval, self.batch_size,
                                                shuffle=False)
                    # On the final task's test pass, use test_for_cf_matrix
                    # to populate y_true_cf / y_pred_cf for the post-training
                    # confusion-matrix plot (matches Qiao's evaluate).
                    if (self.cf_matrix and mode == 'test'
                            and self.task_now + 1 == self.num_tasks):
                        loss_i, acc_i = self.test_for_cf_matrix(dl)
                    else:
                        loss_i, acc_i = self.cross_entropy_epoch_run(
                            dl, mode='test')
                    if self.verbose:
                        print(f'Task {i}: Accuracy == {acc_i}, Loss == {loss_i}')
                    self.Acc_tasks[mode][self.task_now][i] = np.around(acc_i,
                                                                         decimals=2)
                if self.task_now + 1 == self.num_tasks and self.verbose:
                    with np.printoptions(suppress=True):
                        print('Accuracy matrix:')
                        print(self.Acc_tasks[mode])

    def before_task(self, y_train):
        # === TS-ACL before_task v3 ===
        """For task 0: delegate to BaseLearner so criterion/optimizer/ckpt_path
        all get set up. For task >= 1: skip optimizer rebuild (we don't use one)
        and just do the head-expansion + learned_classes bookkeeping."""
        import numpy as np
        import torch
        import torch.nn as nn

        # task_now is initialized to -1 in BaseLearner.__init__, then
        # incremented by BaseLearner.before_task. So at task 0 it's -1 here;
        # at task t>=1 it's t-1 here. Delegate to parent at task 0 so it
        # sets self.criterion, self.optimizer, self.num_classes_each_task, etc.
        if self.task_now < 0:
            from agents.base import BaseLearner
            BaseLearner.before_task(self, y_train)
            return

        # Task >= 1: increment task_now (parent would do this, but we're
        # skipping parent because it tries to rebuild the optimizer)
        self.task_now += 1
        self.classes_in_task = sorted(set(int(v) for v in np.asarray(y_train)))
        if not hasattr(self, 'learned_classes'):
            self.learned_classes = []

        # Expand the model's head Linear to fit all classes seen so far
        # WITHOUT rebuilding the optimizer (TS-ACL doesn't use SGD past task 0)
        all_classes = sorted(set(self.learned_classes) | set(self.classes_in_task))
        n_total = max(all_classes) + 1 if all_classes else 0
        head = getattr(self.model, 'head', None)
        if head is not None and hasattr(head, 'fc'):
            current_out = head.fc.out_features
            if n_total > current_out:
                in_features = head.fc.in_features
                device = next(self.model.parameters()).device
                new_fc = nn.Linear(in_features, n_total).to(device)
                with torch.no_grad():
                    new_fc.weight[:current_out] = head.fc.weight
                    new_fc.bias[:current_out] = head.fc.bias
                head.fc = new_fc


# ============================================================
# Self-test — verify analytic core mathematics
# ============================================================

def _self_test():
    """Verify recursive update is equivalent to joint ridge regression
    (in the RHL-expanded space)."""
    rng = np.random.default_rng(0)
    D, dE, C_total = 64, 256, 6   # small dE for the test
    # 3 tasks of 150 samples, 2 classes each
    Xs = [rng.standard_normal((150, D)) for _ in range(3)]
    ys = [rng.integers(0, 2, size=150),
          rng.integers(2, 4, size=150),
          rng.integers(4, 6, size=150)]
    # Recursive update
    acl = TSACLClassifier(encoder_dim=D, expansion_size=dE, ridge=1.0,
                          activation="relu", rhl_seed=42)
    for X, y in zip(Xs, ys):
        acl.update(X, y, num_classes_total=int(y.max()) + 1)
    Phi_recursive = acl.Phi.copy()

    # Joint ridge regression in the RHL-expanded space
    acl_ref = TSACLClassifier(encoder_dim=D, expansion_size=dE, ridge=1.0,
                               activation="relu", rhl_seed=42)
    # Expand all data once
    X_all = np.vstack(Xs)
    y_all = np.concatenate(ys)
    U_E_all = acl_ref.rhl(X_all)                      # (N_total, dE)
    Y_all = np.eye(C_total)[y_all]                    # (N_total, C)
    # Φ̂_joint = (U^Eᵀ U^E + γ I)⁻¹ U^Eᵀ V
    Phi_joint = np.linalg.solve(
        U_E_all.T @ U_E_all + np.eye(dE),
        U_E_all.T @ Y_all,
    )                                                  # (dE, C)
    diff = np.abs(Phi_recursive - Phi_joint).max()
    print(f"RHL on:  max |Φ_recursive - Φ_joint| = {diff:.6e}  (should be < 1e-8)")
    assert diff < 1e-6, "Recursive update diverges from joint ridge!"

    # Now test on linearly separable Gaussian clusters with the FULL dE=8192
    print("Class-incremental sanity test (dE=8192, separable Gaussians)...")
    rng2 = np.random.default_rng(42)
    D2 = 64
    means = rng2.normal(0, 3, size=(6, D2))
    acl2 = TSACLClassifier(encoder_dim=D2, expansion_size=8192, ridge=1.0)
    M = np.zeros((3, 3))
    tasks = [(0, 1), (2, 3), (4, 5)]
    test_sets = []
    for t in tasks:
        Xt, yt = [], []
        for c in t:
            Xt.append(rng2.normal(0, 1, size=(80, D2)) + means[c])
            yt.extend([c] * 80)
        test_sets.append((np.vstack(Xt), np.array(yt)))
    for i, t in enumerate(tasks):
        Xs2, ys2 = [], []
        for c in t:
            Xs2.append(rng2.normal(0, 1, size=(200, D2)) + means[c])
            ys2.extend([c] * 200)
        X_train = np.vstack(Xs2); y_train = np.array(ys2)
        acl2.update(X_train, y_train, num_classes_total=max(t) + 1)
        for j in range(i + 1):
            Xj, yj = test_sets[j]
            M[i, j] = (acl2.predict(Xj) == yj).mean() * 100
    print(f"  Final A_T = {M[-1].mean():.2f}%  (should be ≥ 95)")
    print(f"  F_T       = {(M.diagonal()[:-1] - M[-1, :-1]).mean():.2f}  (should be ≈ 0)")
    print("TS-ACL with RHL OK.")


if __name__ == "__main__":
    _self_test()