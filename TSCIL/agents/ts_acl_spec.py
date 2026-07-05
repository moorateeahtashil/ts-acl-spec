"""TS-ACL-SPEC: TS-ACL with a fixed time-frequency feature front-end.

Extends TS-ACL by concatenating a training-free per-channel EMG feature bank
(time-domain: MAV, RMS, waveform length, variance, log-RMS, zero-crossings,
slope-sign-changes, Willison amplitude; frequency-domain via rFFT: spectral
centroid, mean power, spectral entropy, median-frequency proxy, hi/lo band
ratio) onto the existing multi-scale GAP features (base features left UNCHANGED;
only the appended spectral block is L2-normalized and lambda-scaled), BEFORE
the RHL + recursive ridge. The analytic core is inherited unchanged -> zero forgetting, replay-free,
closed-form all preserved. SPEC_USE=0 reduces EXACTLY to TS-ACL.

Knobs (env): SPEC_USE(1) SPEC_TIME(1) SPEC_FREQ(1) SPEC_LAMBDA(1.0).
Inherited: TSACL_RIDGE, TSACL_ENSEMBLE_N, tsacl_expansion.
"""
import os
import numpy as np
import torch
from agents.ts_acl import TSACL


class TSACL_SPEC(TSACL):
    # --- config read from env (NOT cached in __init__, to dodge init-order) ---
    def _spec_cfg(self):
        g = os.environ.get
        return {'use': int(g('SPEC_USE', '1')),
                'time': int(g('SPEC_TIME', '1')),
                'freq': int(g('SPEC_FREQ', '1')),
                'lam': float(g('SPEC_LAMBDA', '1.0'))}

    def _spec_per_channel(self, cfg):
        return (8 if cfg['time'] else 0) + (5 if cfg['freq'] else 0)

    def _n_channels(self):
        enc = getattr(self.model, 'encoder', None)
        if enc is not None and hasattr(enc, 'stacks'):
            for layer in enc.stacks[0]:
                if isinstance(layer, torch.nn.Conv1d):
                    return int(layer.in_channels)
        return None

    # --- size the RHL to the WIDENED feature (called by parent __init__) ---
    def _infer_feature_dim(self):
        base = super()._infer_feature_dim()
        cfg = self._spec_cfg()
        if not cfg['use']:
            return base
        C = self._n_channels()
        if not C:
            # The spectral bank could NOT size itself (encoder layout not
            # recognized by _n_channels). Without this, SPEC would silently
            # fall back to plain TS-ACL with no error. If SPEC_STRICT=1, fail
            # loudly so a misconfigured run on a new dataset is caught instead
            # of producing baseline numbers mislabeled as SPEC.
            if int(os.environ.get('SPEC_STRICT', '0')):
                raise RuntimeError(
                    "TSACL_SPEC: SPEC_USE=1 but _n_channels() returned None — "
                    "the spectral front-end cannot size itself for this encoder. "
                    "SPEC would silently reduce to plain TS-ACL. Check the "
                    "encoder's .stacks[0] Conv1d in_channels. Set SPEC_STRICT=0 "
                    "to allow the (baseline) fallback."
                )
            return base
        widened = base + self._spec_per_channel(cfg) * C
        # Optional one-line confirmation that the feature vector is actually
        # widened (prints once at construction). Quiet unless SPEC_VERBOSE=1.
        if int(os.environ.get('SPEC_VERBOSE', '0')):
            print(f"[TSACL_SPEC] feature dim: base={base} + "
                  f"{self._spec_per_channel(cfg)}/ch x {C}ch = {widened} "
                  f"(time={cfg['time']} freq={cfg['freq']} lam={cfg['lam']})")
        return widened

    # --- the fixed EMG time/frequency bank: x is (N, L, C) ---
    def _spec_features(self, x, cfg):
        N, L, C = x.shape
        eps = 1e-8
        feats = []
        if cfg['time']:
            ax = 1
            mav = x.abs().mean(ax)
            rms = torch.sqrt((x ** 2).mean(ax) + eps)
            diff = x[:, 1:, :] - x[:, :-1, :]
            wl = diff.abs().sum(ax) / L
            var = x.var(ax, unbiased=False)
            logrms = torch.log(rms + eps)
            sign = torch.sign(x)
            zc = (sign[:, 1:, :] * sign[:, :-1, :] < 0).float().sum(ax) / L
            d1 = diff[:, 1:, :]; d2 = diff[:, :-1, :]
            ssc = (d1 * d2 < 0).float().sum(ax) / L
            wamp = (diff.abs() > diff.abs().mean(ax, keepdim=True)).float().sum(ax) / L
            feats += [torch.log1p(mav), torch.log1p(rms), wl, torch.log1p(var),
                      logrms, zc, ssc, wamp]
        if cfg['freq']:
            Xf = torch.fft.rfft(x, dim=1)
            P = Xf.real ** 2 + Xf.imag ** 2          # (N, F, C)
            Fd = P.shape[1]
            Psum = P.sum(1) + eps                     # (N, C)
            freqs = torch.arange(Fd, device=x.device).float().view(1, Fd, 1)
            centroid = (freqs * P).sum(1) / Psum / max(Fd - 1, 1)
            meanpow = torch.log1p(P.mean(1))
            pn = P / Psum.unsqueeze(1)
            entropy = -(pn * torch.log(pn + eps)).sum(1) / float(np.log(max(Fd, 2)))
            cdf = torch.cumsum(pn, dim=1)
            medf = (cdf < 0.5).float().sum(1) / Fd
            half = max(Fd // 2, 1)
            low = P[:, :half, :].sum(1) + eps; high = P[:, half:, :].sum(1) + eps
            ratio = torch.log1p(high / low)
            feats += [centroid, meanpow, entropy, medf, ratio]
        S = torch.cat(feats, dim=1)                   # (N, per_channel * C)
        return torch.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)

    # --- widen the feature vector that feeds the RHL ---
    def _multi_scale_feature(self, x):
        base = super()._multi_scale_feature(x)
        if isinstance(base, (tuple, list)):
            base = base[0]
        cfg = self._spec_cfg()
        if not cfg['use']:
            return base                                # exact TS-ACL passthrough
        if not torch.is_tensor(x):
            x = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=base.device)
        x = x.to(base.device).float()
        spec = self._spec_features(x, cfg)             # (N, per*C)
        if spec is None or spec.shape[1] == 0:
            return base
        # PURE ADD-ON: leave the base TS-ACL features EXACTLY as the parent
        # produces them (no extra normalization), and only scale the NEW
        # spectral block. This makes TS-ACL-SPEC a strict superset of TS-ACL:
        # identical features + appended spectral columns. SPEC's only change
        # over TS-ACL is the extra columns.
        spec_n = spec / (spec.norm(dim=1, keepdim=True) + 1e-8)
        return torch.cat([base, cfg['lam'] * spec_n], dim=1)