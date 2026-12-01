"""Windowing, splitting, scaling and batching for the traffic datasets.

Every sample is described by
  x      (in_steps, N, F)  F=6: scaled speed, observed mask, tod sin/cos, dow sin/cos
  t_idx  (in_steps, 2)     integer time-of-day index (0..287) and day-of-week (0..6)
  y      (out_steps, N)    scaled target speeds
  ymask  (out_steps, N)    True where the target reading exists

Windows are generated for every target start index and then split sequentially
70/10/20 -- the standard protocol used by DCRNN / Graph WaveNet / STID.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from common import DATASETS, IN_STEPS, OUT_STEPS


def _holiday_flags(timestamps: np.ndarray) -> np.ndarray:
    """1.0 on US federal holidays (observed) and 0.0 otherwise."""
    dt = pd.to_datetime(timestamps, unit="s")
    try:
        from pandas.tseries.holiday import USFederalHolidayCalendar

        cal = USFederalHolidayCalendar()
        holidays = cal.holidays(start=dt.min(), end=dt.max())
        flags = dt.normalize().isin(holidays.normalize())
    except Exception:
        flags = np.zeros(len(dt), dtype=bool)
    return flags.astype(np.float32)


class TrafficData:
    def __init__(self, dataset: str, in_steps: int = IN_STEPS, out_steps: int = OUT_STEPS):
        spec = DATASETS[dataset]
        z = np.load(spec["npz"])
        self.dataset = dataset
        self.name = spec["display"]
        self.values = z["values"].astype(np.float32)         # (T, N) mph, 0 == missing
        self.mask = z["mask"].astype(bool)                   # (T, N)
        self.timestamps = z["timestamps"].astype(np.int64)   # (T,) seconds
        self.adj = z["adj"].astype(np.float32)               # (N, N) raw
        self.sensor_ids = z["sensor_ids"].astype(str)
        self.lat = z["lat"].astype(np.float64)
        self.lon = z["lon"].astype(np.float64)
        self.num_steps, self.num_nodes = self.values.shape
        self.in_steps, self.out_steps = in_steps, out_steps

        # ---- scaling statistics from the training portion only -------------
        train_end = int(round(self.num_steps * spec["split"][0]))
        train_obs = self.values[:train_end][self.mask[:train_end]]
        self.mean = float(train_obs.mean())
        self.std = float(train_obs.std())
        self.scaled = np.where(self.mask, (self.values - self.mean) / self.std, 0.0).astype(np.float32)

        # ---- time covariates ------------------------------------------------
        dt = pd.to_datetime(self.timestamps, unit="s")
        tod = (dt.hour * 12 + dt.minute // 5).to_numpy().astype(np.int64)   # 0..287
        dow = dt.day_of_week.to_numpy().astype(np.int64)                     # 0..6
        self.tod_idx, self.dow_idx = tod, dow
        tod_ang = 2.0 * np.pi * tod / 288.0
        dow_ang = 2.0 * np.pi * dow / 7.0
        self.covariates = np.stack(
            [np.sin(tod_ang), np.cos(tod_ang), np.sin(dow_ang), np.cos(dow_ang)], axis=1
        ).astype(np.float32)                                                # (T, 4)
        self.holiday = _holiday_flags(self.timestamps)                      # (T,)

        # ---- free-flow reference speed per sensor (train period) ------------
        q = np.nanpercentile(
            np.where(self.mask[:train_end], self.values[:train_end], np.nan), 85, axis=0
        )
        q = np.where(np.isfinite(q), q, np.nanmean(np.where(self.mask[:train_end], self.values[:train_end], np.nan), axis=0))
        self.free_flow_speed = q.astype(np.float32)                          # (N,)

        # ---- window index splits -------------------------------------------
        starts = np.arange(self.in_steps, self.num_steps - self.out_steps + 1)
        n = len(starts)
        n_tr = int(round(n * spec["split"][0]))
        n_va = int(round(n * spec["split"][1]))
        self.starts = starts                                   # target start index in the series
        self.split_idx = {
            "train": starts[:n_tr],
            "val": starts[n_tr:n_tr + n_va],
            "test": starts[n_tr + n_va:],
        }
        self.split_bounds = {
            "train": (int(starts[0]), int(starts[n_tr - 1])),
            "val": (int(starts[n_tr]), int(starts[n_tr + n_va - 1])),
            "test": (int(starts[n_tr + n_va]), int(starts[-1])),
        }

    # ------------------------------------------------------------------
    @property
    def adj_tensor(self) -> torch.Tensor:
        return torch.from_numpy(self.adj)

    def n_samples(self, split: str) -> int:
        return len(self.split_idx[split])

    def make_batch(self, sel: np.ndarray) -> dict:
        """Vectorised batch assembly; `sel` are target start indices."""
        in_off = np.arange(-self.in_steps, 0)
        out_off = np.arange(0, self.out_steps)
        in_idx = sel[:, None] + in_off[None, :]          # (B, in_steps)
        out_idx = sel[:, None] + out_off[None, :]        # (B, out_steps)

        x_val = self.scaled[in_idx]                      # (B, T, N)
        x_mask = self.mask[in_idx].astype(np.float32)    # (B, T, N)
        cov = self.covariates[in_idx]                    # (B, T, 4)
        cov = np.broadcast_to(cov[:, :, None, :], (len(sel), self.in_steps, self.num_nodes, 4))
        x = np.concatenate([x_val[..., None], x_mask[..., None], cov], axis=-1)  # (B,T,N,6)
        t_idx = np.stack([self.tod_idx[in_idx], self.dow_idx[in_idx]], axis=-1).astype(np.int64)

        y = self.scaled[out_idx]                              # (B, H, N)
        ymask = self.mask[out_idx].astype(np.float32)         # (B, H, N)

        return {
            "x": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "t": torch.from_numpy(np.ascontiguousarray(t_idx)),
            "y": torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)),
            "ymask": torch.from_numpy(np.ascontiguousarray(ymask, dtype=np.float32)),
            "start": torch.from_numpy(np.ascontiguousarray(sel, dtype=np.int64)),
        }

    def iterate(self, split: str, batch_size: int = 64, shuffle: bool = False, seed: int = 0):
        ids = self.split_idx[split]
        if shuffle:
            rng = np.random.default_rng(seed)
            ids = ids[rng.permutation(len(ids))]
        for i in range(0, len(ids), batch_size):
            yield self.make_batch(ids[i:i + batch_size])

    # ------------------------------------------------------------------
    def inverse(self, x_scaled) -> np.ndarray:
        return np.asarray(x_scaled, dtype=np.float32) * self.std + self.mean

    def free_flow_ratio(self, speeds) -> np.ndarray:
        """Speed as a fraction of each sensor's free-flow reference speed."""
        return np.asarray(speeds, dtype=np.float32) / self.free_flow_speed[None, None, :]


def load_dataset(dataset: str) -> TrafficData:
    return TrafficData(dataset)
