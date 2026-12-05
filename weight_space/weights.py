"""Load and format network weights.

Chess-GPT checkpoints are PyTorch zip archives. `load_torch_zip` reads them with
numpy and a restricted unpickler that allows only the three globals a plain
state dict needs, so no torch install is required and no pickled code runs.
"""

from __future__ import annotations

import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name: str):
        if name not in _DTYPES:
            raise pickle.UnpicklingError(f"unsupported storage type torch.{name}")
        self.dtype = _DTYPES[name]


def _rebuild_tensor_v2(storage, offset, size, stride, *_):
    item = storage.itemsize
    return np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)
    ).copy()


class _Unpickler(pickle.Unpickler):
    def __init__(self, data: bytes, zf: zipfile.ZipFile, prefix: str, skip: tuple[str, ...]):
        super().__init__(io.BytesIO(data))
        self.zf, self.prefix, self.cache = zf, prefix, {}

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            import collections

            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if module == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")

    def persistent_load(self, pid):
        kind, stype, key, _location, _numel = pid
        if kind != "storage":
            raise pickle.UnpicklingError(f"unexpected persistent id {kind}")
        if key not in self.cache:
            raw = self.zf.read(f"{self.prefix}/data/{key}")
            self.cache[key] = np.frombuffer(raw, dtype=stype.dtype)
        return self.cache[key]


def load_torch_zip(path: str | Path) -> dict:
    """Load a torch.save() zip checkpoint into nested dicts of numpy arrays."""
    with zipfile.ZipFile(path) as zf:
        pkl = next(n for n in zf.namelist() if n.endswith("/data.pkl"))
        prefix = pkl[: -len("/data.pkl")]
        byteorder = zf.read(f"{prefix}/byteorder").decode() if f"{prefix}/byteorder" in zf.namelist() else "little"
        if byteorder != "little":
            raise ValueError("big-endian checkpoints are not supported")
        return _Unpickler(zf.read(pkl), zf, prefix, ()).load()


def nanogpt_state_dict(ckpt: dict) -> dict[str, np.ndarray]:
    """The model weights only, with torch.compile's `_orig_mod.` prefix removed.
    Optimizer state and training config are dropped on purpose."""
    sd = ckpt["model"] if "model" in ckpt else ckpt
    return {k.removeprefix("_orig_mod."): np.asarray(v, dtype=np.float32) for k, v in sd.items()}


def nanogpt_to_blocks(sd: dict[str, np.ndarray], n_layer: int, n_embd: int) -> dict[str, np.ndarray]:
    """Rename nanoGPT weights to the blog's Exp 3 names (matrices stay (out, in)).

    Returns only the transformer blocks; embeddings, final LN and lm_head are left
    out, as in the blog. Bias tensors are included only if the checkpoint has them.
    """
    out = {}
    for l in range(n_layer):
        p = f"transformer.h.{l}."
        q, k, v = np.split(sd[p + "attn.c_attn.weight"], 3, axis=0)
        out[f"ln1_w.{l}"] = sd[p + "ln_1.weight"]
        out[f"W_q.{l}"], out[f"W_k.{l}"], out[f"W_v.{l}"] = q, k, v
        out[f"W_o.{l}"] = sd[p + "attn.c_proj.weight"]
        out[f"ln2_w.{l}"] = sd[p + "ln_2.weight"]
        out[f"W_fc.{l}"] = sd[p + "mlp.c_fc.weight"]
        out[f"W_proj.{l}"] = sd[p + "mlp.c_proj.weight"]
        for src, dst in [("ln_1.bias", "ln1_b"), ("ln_2.bias", "ln2_b")]:
            if p + src in sd:
                out[f"{dst}.{l}"] = sd[p + src]
        if p + "attn.c_attn.bias" in sd:
            bq, bk, bv = np.split(sd[p + "attn.c_attn.bias"], 3)
            out[f"b_q.{l}"], out[f"b_k.{l}"], out[f"b_v.{l}"] = bq, bk, bv
        for src, dst in [("attn.c_proj.bias", "b_o"), ("mlp.c_fc.bias", "b_fc"), ("mlp.c_proj.bias", "b_proj")]:
            if p + src in sd:
                out[f"{dst}.{l}"] = sd[p + src]
    assert out["W_q.0"].shape == (n_embd, n_embd)
    return out


def nanogpt_full(sd: dict[str, np.ndarray], n_layer: int, n_embd: int) -> dict[str, np.ndarray]:
    """Blocks plus the input and output layers, for ground truth and evaluation (never shown to the reader)."""
    full = nanogpt_to_blocks(sd, n_layer, n_embd)
    full["tok_emb"] = sd["transformer.wte.weight"]
    full["pos_emb"] = sd["transformer.wpe.weight"]
    full["lnf_w"] = sd["transformer.ln_f.weight"]
    if "transformer.ln_f.bias" in sd:
        full["lnf_b"] = sd["transformer.ln_f.bias"]
    full["W_out"] = sd["lm_head.weight"]
    return full


def checkpoint_info(ckpt: dict) -> dict:
    """Small, non-tensor metadata from a checkpoint (model_args, iter_num, best_val_loss, config keys)."""
    info = {}
    for key in ("model_args", "iter_num", "best_val_loss"):
        if key in ckpt:
            val = ckpt[key]
            info[key] = val.item() if isinstance(val, np.ndarray) and val.size == 1 else val
    if isinstance(ckpt.get("config"), dict):
        info["config"] = {k: v for k, v in ckpt["config"].items() if isinstance(v, (int, float, str, bool))}
    return info
