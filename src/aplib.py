"""Shared pieces of the scale audit: embedded splits, detectors, scoring.

API
---
open_split(directory, limit=None) -> EmbeddedSplit
    Reads a split written by embed.py (for example cache/emb/L512/xsum_test).
    limit=N keeps the first N documents of the manifest order.
    Attributes: ids (list of str), lengths (int32 array, valid tokens per document),
    n, dim, max_len. Methods:
        batch(indices) -> (x, mask): x is float32 [B, S, dim], zero padded, with S the
            longest document in the batch; mask is bool [B, S], True on valid tokens.
        batch_on(indices, device) -> the same pair, already on the device.
        tokens(i) -> int32 array with the token ids of document i.
        mean_pooled() -> float64 [n, dim], mean over valid tokens.

make_detector(config, padded=False) -> the upstream ap_ood.APOOD (or PaddedAPOOD)
    config keys: feature_dim, n_heads, n_queries, beta, init_std (a number or
    "feature_dim"), similarity, normalization.

save_detector(path, detector, config, extra=None)
    Writes {"state_dict", "config", "extra"}. The state dict holds the queries and the
    two buffers of the fitted mean (_mean, _cum_log_Z).

load_detector(path) -> the upstream APOOD in eval mode on the CPU, with its fitted mean.
    The file's config and extra are attached as detector.audit_config and
    detector.audit_extra.

score_split(detector, split, batch_docs=32, device=None) -> (ids, scores)
    scores is a float64 array with one value per document, in the order of ids.
    The sign is upstream's (predict_mean in method/ap_ood.py): score = minus the loss,
    so a HIGHER score means MORE in-distribution. A document is rejected when its score
    falls below the threshold.

PaddedAPOOD
    Subclass of the upstream class that overrides only _pairwise_similarity. Upstream
    scatters the similarities of the valid tokens into a padded tensor through broadcast
    index tensors, which needs several times the memory of the result. The override
    computes the same padded tensor with one matrix product. check_padded.py shows on
    real batches that loss and gradients agree. Loss, normaliser, mean and parameters
    are upstream's.

Smaller helpers: footprint_mb(), thermal_note(), past_stop_time(), sha256_file(),
auroc(), pick_device().
"""
import hashlib
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ap_ood import APOOD

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
UPSTREAM_COMMIT = "50dd0ba60f78be73021775b49efc83f2f334a82f"


# ----------------------------------------------------------------------------- machine

def footprint_mb(pid=None):
    """(current, peak) phys_footprint of a process in MB, read from macOS footprint."""
    pid = os.getpid() if pid is None else pid
    try:
        out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return float("nan"), float("nan")
    unit = {"KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}
    now = peak = float("nan")
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "phys_footprint:":
            now = float(parts[1]) * unit.get(parts[2], float("nan"))
        if len(parts) >= 3 and parts[0] == "phys_footprint_peak:":
            peak = float(parts[1]) * unit.get(parts[2], float("nan"))
    return now, peak


def thermal_note():
    """One line from pmset about CPU speed limits, or an empty string."""
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""
    return " | ".join(line.strip() for line in out.splitlines() if line.strip())


def cpu_is_limited(note):
    """True when pmset reports a CPU speed limit below 100."""
    for part in note.split("|"):
        if "CPU_Speed_Limit" in part:
            try:
                return int(part.split("=")[1]) < 100
            except (IndexError, ValueError):
                return False
    return False


def past_stop_time():
    """True once the local time passes AUDIT_STOP_AT (ISO, for example 2026-12-08T03:25)."""
    stop = os.environ.get("AUDIT_STOP_AT")
    return bool(stop) and datetime.now() >= datetime.fromisoformat(stop)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pick_device(name=None):
    if name in (None, "auto"):
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def rest(device, step, every=10, pause=0.02):
    """Keep the GPU from being pinned: a short pause per batch, and free cached blocks."""
    if device.type == "mps":
        time.sleep(pause)
        if step % every == 0:
            torch.mps.empty_cache()


# ----------------------------------------------------------------------------- splits

class EmbeddedSplit:
    """Memory-mapped view of one embedded split (valid-token embeddings in fp16)."""

    def __init__(self, directory, limit=None):
        self.directory = Path(directory)
        with open(self.directory / "meta.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.max_len = int(self.meta["max_len"])
        chunk_docs = int(self.meta["chunk_docs"])
        n_total = int(self.meta["n_docs"]) if limit is None else int(limit)
        self._emb, self._tok = [], []
        self._fd, self._fd_lock = {}, threading.Lock()
        self._readers = ThreadPoolExecutor(max_workers=4)
        self.ids, lengths, self._where = [], [], []
        c = 0
        while len(self.ids) < n_total:
            stem = self.directory / f"c{c:05d}"
            if not (stem.with_suffix(".len.npy")).exists():
                raise FileNotFoundError(
                    f"{self.directory}: chunk {c} is missing, only {len(self.ids)} of {n_total} documents are embedded"
                )
            lens = np.load(stem.with_suffix(".len.npy"))
            with open(stem.with_suffix(".ids.json"), encoding="utf-8") as f:
                ids = json.load(f)
            assert len(ids) == len(lens)
            if len(lens) < chunk_docs and len(self.ids) + len(lens) < n_total:
                raise FileNotFoundError(f"{self.directory}: chunk {c} is short, embed more documents first")
            self._emb.append(np.load(stem.with_suffix(".emb.npy"), mmap_mode="r"))
            self._tok.append(np.load(stem.with_suffix(".tok.npy"), mmap_mode="r"))
            starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
            assert self._emb[-1].shape[0] == int(lens.sum())
            for i in range(len(lens)):
                if len(self.ids) == n_total:
                    break
                self.ids.append(ids[i])
                lengths.append(int(lens[i]))
                self._where.append((c, int(starts[i])))
            c += 1
        self.lengths = np.array(lengths, dtype=np.int32)
        self.n = len(self.ids)
        self.dim = int(self._emb[0].shape[1])

    def __len__(self):
        return self.n

    def _rows(self, i):
        """Embeddings of document i, read with one pread.

        Going through the memory map instead costs a page fault per 16 KB, which made
        random batches over the 20,000-document split several times slower.
        """
        c, start = self._where[i]
        n = int(self.lengths[i])
        if c not in self._fd:
            with self._fd_lock:
                if c not in self._fd:
                    self._fd[c] = os.open(self._emb[c].filename, os.O_RDONLY)
        width = self.dim * 2
        raw = os.pread(self._fd[c], n * width, int(self._emb[c].offset) + start * width)
        return np.frombuffer(raw, dtype=np.float16).reshape(n, self.dim)

    def tokens(self, i):
        c, start = self._where[i]
        return np.asarray(self._tok[c][start : start + int(self.lengths[i])])

    def batch(self, indices, half=False):
        indices = [int(i) for i in indices]
        longest = int(self.lengths[indices].max())
        x = np.zeros((len(indices), longest, self.dim), dtype=np.float16)
        mask = np.zeros((len(indices), longest), dtype=bool)

        def fill(row):
            n = int(self.lengths[indices[row]])
            x[row, :n] = self._rows(indices[row])
            mask[row, :n] = True

        if len(indices) >= 16:
            list(self._readers.map(fill, range(len(indices))))  # the reads overlap, the disk is the limit
        else:
            for row in range(len(indices)):
                fill(row)
        x = torch.from_numpy(x)
        return (x if half else x.float()), torch.from_numpy(mask)

    def batch_on(self, indices, device):
        """The same batch as fp32 on a device; the fp16 to fp32 step runs on the device."""
        x, mask = self.batch(indices, half=True)
        return x.to(device).float(), mask.to(device)

    def mean_pooled(self):
        out = np.zeros((self.n, self.dim), dtype=np.float64)
        for i in range(self.n):
            out[i] = np.asarray(self._rows(i), dtype=np.float32).mean(axis=0, dtype=np.float64)
        return out


def open_split(directory, limit=None):
    return EmbeddedSplit(directory, limit=limit)


def split_dir(max_len, name):
    return CACHE / "emb" / f"L{int(max_len)}" / name


# ----------------------------------------------------------------------------- detector

class PaddedAPOOD(APOOD):
    """Upstream APOOD with a lighter way to build the padded similarity tensor."""

    def _pairwise_similarity(self, x, y, x_mask=None, y_mask=None):
        if self.similarity != "dot" or x_mask is not None:
            return super()._pairwise_similarity(x, y, x_mask, y_mask)
        a, i, f = x.shape
        b, j, _ = y.shape
        if y_mask is not None:
            # Upstream leaves zeros at padded positions. My batches are zero padded already;
            # zeroing in place makes it hold for any input without a second copy of y.
            pad = ~y_mask.bool().unsqueeze(-1)
            y = y.masked_fill(pad, 0.0) if y.requires_grad else y.masked_fill_(pad, 0.0)
        sims = x.reshape(a * i, f) @ y.reshape(b * j, f).transpose(0, 1)
        return sims.view(a, i, b, j).transpose(1, 2)


def make_detector(config, padded=False):
    cls = PaddedAPOOD if padded else APOOD
    return cls(
        feature_dim=int(config["feature_dim"]),
        n_heads=int(config["n_heads"]),
        n_queries=int(config["n_queries"]),
        beta=float(config["beta"]),
        similarity=config.get("similarity", "dot"),
        init_std=config["init_std"],
        normalization=bool(config.get("normalization", True)),
    )


def save_detector(path, detector, config, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to("cpu").clone() for k, v in detector.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": state, "config": dict(config), "extra": extra or {}}, tmp)
    os.replace(tmp, path)


def load_detector(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    detector = make_detector(blob["config"], padded=False)
    detector.load_state_dict(blob["state_dict"])
    detector.audit_config = blob["config"]
    detector.audit_extra = blob.get("extra", {})
    detector.eval()
    return detector


@torch.no_grad()
def score_split(detector, split, batch_docs=32, device=None):
    """Per-document scores, higher = more in-distribution (upstream's predict_mean)."""
    device = next(detector.parameters()).device if device is None else torch.device(device)
    detector.to(device).eval()
    order = np.argsort(split.lengths, kind="stable")
    scores = np.zeros(split.n, dtype=np.float64)
    for k, start in enumerate(range(0, split.n, batch_docs)):
        idx = order[start : start + batch_docs]
        x, mask = split.batch_on(idx, device)
        s = -detector(x, mask)
        scores[idx] = s.cpu().double().numpy()
        rest(device, k)
    return list(split.ids), scores


@torch.no_grad()
def fit_mean(detector, split, batch_docs=64, device=None):
    """Fit the detector's mean on every document of a split, as upstream's _compute_mean."""
    device = next(detector.parameters()).device if device is None else torch.device(device)
    detector.reset_mean()
    for k, start in enumerate(range(0, split.n, batch_docs)):
        x, mask = split.batch_on(range(start, min(start + batch_docs, split.n)), device)
        detector.partial_fit_mean(x, mask)
        rest(device, k)


@torch.no_grad()
def attention_entropy(detector, x, mask):
    """Mean normalised entropy of the attention over (queries x valid tokens), per head and document."""
    sims = detector._pairwise_similarity(detector.params, x, None, mask)
    b, s = mask.shape
    m4 = mask.bool().reshape(1, b, 1, s)
    logits = (detector.beta * sims).masked_fill(~m4, -float("inf"))
    log_p = logits - torch.logsumexp(logits, dim=(-2, -1), keepdim=True)
    p = log_p.exp().masked_fill(~m4, 0.0)
    ent = -(p * log_p.masked_fill(~m4, 0.0)).sum(dim=(-2, -1))
    max_ent = torch.log((mask.float().sum(dim=1) * detector.n_queries).clamp(min=2.0)).unsqueeze(0)
    return float((ent / max_ent).mean().item())


# ----------------------------------------------------------------------------- metric

def auroc(id_scores, ood_scores):
    """AUROC with in-distribution as the positive class, ties counted as one half."""
    from scipy.stats import rankdata

    id_scores = np.asarray(id_scores, dtype=np.float64)
    ood_scores = np.asarray(ood_scores, dtype=np.float64)
    ranks = rankdata(np.concatenate([id_scores, ood_scores]))
    n_id, n_ood = len(id_scores), len(ood_scores)
    return float((ranks[:n_id].sum() - n_id * (n_id + 1) / 2) / (n_id * n_ood))
