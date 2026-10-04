"""Pinned llama.cpp GGUF activation access for Opium Bench.

Only the last input position is observed/edited. The scheduler waits for the
selected block, this module copies its residual vector, and descendants execute
after the optional write. Quantized weights remain on the selected GPU.
"""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
import numpy as np

LLAMA_COMMIT = "926862e574617d5e5ab9e9c9bae317f98237f583"
DEFAULT_DLL = r"D:\opium-bench-local\native\build\bin\opium_native.dll"
_I = C.POINTER(C.c_int32)
_F = C.POINTER(C.c_float)
_HOOK = C.CFUNCTYPE(C.c_int, C.c_int, _F, C.c_int, C.c_void_p)


class NativeModel:
    def __init__(self, path, n_ctx=32768, n_batch=512, threads=8, dll_path=None):
        self.path = str(Path(path).resolve())
        self.n_batch = int(n_batch)
        if not 1 <= self.n_batch <= n_ctx:
            raise ValueError("n_batch must be positive and no larger than context")
        dll = Path(dll_path or os.environ.get("OPIUM_NATIVE_DLL", DEFAULT_DLL))
        if not dll.is_file():
            raise FileNotFoundError(f"Native bridge missing: {dll}")
        self._dll_dirs = []
        if os.name == "nt":
            for directory in (dll.parent, dll.parent.parent / "llama" / "bin",
                              Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64"),
                              Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin")):
                if directory.is_dir():
                    self._dll_dirs.append(os.add_dll_directory(str(directory)))
        self._lib = C.CDLL(str(dll))
        signatures = {
            "ob_error": ([C.c_void_p], C.c_char_p),
            "ob_load": ([C.c_char_p, C.c_int, C.c_int, C.c_int], C.c_void_p),
            "ob_free": ([C.c_void_p], None),
            "ob_reset": ([C.c_void_p], None),
            "ob_layers": ([C.c_void_p], C.c_int),
            "ob_hidden": ([C.c_void_p], C.c_int),
            "ob_vocab": ([C.c_void_p], C.c_int),
            "ob_context": ([C.c_void_p], C.c_int),
            "ob_meta_count": ([C.c_void_p], C.c_int),
            "ob_meta_key": ([C.c_void_p, C.c_int, C.c_void_p, C.c_int], C.c_int),
            "ob_meta_value": ([C.c_void_p, C.c_int, C.c_void_p, C.c_int], C.c_int),
            "ob_template": ([C.c_void_p], C.c_char_p),
            "ob_is_eog": ([C.c_void_p, C.c_int], C.c_int),
            "ob_tokenize": ([C.c_void_p, C.c_char_p, C.c_int, _I, C.c_int, C.c_int, C.c_int], C.c_int),
            "ob_detokenize": ([C.c_void_p, _I, C.c_int, C.c_void_p, C.c_int, C.c_int], C.c_int),
            "ob_eval": ([C.c_void_p, _I, C.c_int, C.c_uint64, _HOOK, C.c_void_p, _F], C.c_int),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self._lib, name)
            fn.argtypes, fn.restype = args, result
        self._handle = self._lib.ob_load(self.path.encode("utf-8"), int(n_ctx), self.n_batch, int(threads))
        if not self._handle:
            raise RuntimeError(self._lib.ob_error(None).decode("utf-8", errors="replace"))
        self.layer_count = self.n_layers = self._lib.ob_layers(self._handle)
        self.hidden_size = self.n_embd = self._lib.ob_hidden(self._handle)
        self.context_length = self.n_ctx = self._lib.ob_context(self._handle)
        self.vocab_size = self._lib.ob_vocab(self._handle)
        self.metadata = {}
        for i in range(self._lib.ob_meta_count(self._handle)):
            self.metadata[self._meta_string(self._lib.ob_meta_key, i)] = self._meta_string(self._lib.ob_meta_value, i)
        template = self._lib.ob_template(self._handle)
        self.chat_template = template.decode("utf-8") if template else None
        if self.chat_template:
            self.metadata["tokenizer.chat_template"] = self.chat_template
        self.version = {"llama_cpp_commit": LLAMA_COMMIT, "bridge": "opium-native-v1",
                        "backend": "CUDA", "n_gpu_layers": "all", "mtp": False,
                        "kv_cache": "f16", "callback": "l_out-final-position-f32"}
        self.position = 0

    def _meta_string(self, fn, i):
        size = 1024
        while True:
            buf = C.create_string_buffer(size)
            n = fn(self._handle, i, buf, size)
            if n >= 0 and n < size:
                return buf.value.decode("utf-8", errors="replace")
            size = max(size * 2, abs(n) + 1)
            if size > 4 * 1024 * 1024:
                raise RuntimeError("GGUF metadata exceeds safety limit")

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.ob_free(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()

    def reset(self):
        """Clear recurrent state and KV cache, including underlying buffers."""
        self._lib.ob_reset(self._handle)
        self.position = 0

    def is_eog(self, token):
        return bool(self._lib.ob_is_eog(self._handle, int(token)))

    def tokenize(self, text, add_special=False, parse_special=True):
        b = text.encode("utf-8")
        size = max(8, len(b) + 16)
        while True:
            out = np.empty(size, dtype=np.int32)
            n = self._lib.ob_tokenize(self._handle, b, len(b), out.ctypes.data_as(_I), size,
                                      int(add_special), int(parse_special))
            if n >= 0:
                return out[:n].tolist()
            size = -n

    def detokenize(self, tokens, special=True):
        ids = np.ascontiguousarray(tokens, dtype=np.int32)
        size = max(16, len(ids) * 8)
        while True:
            out = C.create_string_buffer(size)
            n = self._lib.ob_detokenize(self._handle, ids.ctypes.data_as(_I), len(ids), out, size, int(special))
            if n >= 0:
                return out.raw[:n].decode("utf-8", errors="replace")
            size = -n

    def eval(self, tokens, capture_layers=(), edit_layer=None, edit_fn=None):
        """Return (last-position logits, {layer: pre-edit residual}).

        Inputs are appended to current state. Oversized batches are chunked with
        callbacks only on their final chunk; therefore only the full input's last
        position is edited. edit_fn(vector)->vector runs once at edit_layer; its
        exceptions abort the result and propagate. Captured descendants observe
        the altered residual. Reset before an independent prompt/trial.
        """
        ids = np.ascontiguousarray(tokens, dtype=np.int32)
        if ids.ndim != 1 or len(ids) == 0:
            raise ValueError("eval requires nonempty one-dimensional token ids")
        if self.position + len(ids) > self.n_ctx:
            raise ValueError("Input exceeds configured context")
        layers = {int(i) for i in capture_layers}
        if edit_layer is not None:
            if not callable(edit_fn):
                raise ValueError("edit_fn required with edit_layer")
            layers.add(int(edit_layer))
        if any(i < 0 or i >= self.layer_count for i in layers):
            raise ValueError("Capture layer outside main decoder block range")
        mask = sum(1 << i for i in layers)
        captures, callback_errors = {}, []

        def intercept(layer, ptr, length, _):
            try:
                view = np.ctypeslib.as_array(ptr, shape=(length,))
                vector = view.copy()
                captures[layer] = vector
                if edit_layer == layer:
                    result = edit_fn(vector.copy())
                    if result is None:
                        return 0
                    edited = np.asarray(result, dtype=np.float32)
                    if edited.shape != vector.shape or not np.isfinite(edited).all():
                        raise ValueError("edit_fn returned invalid residual")
                    view[:] = edited
                    return 1
                return 0
            except BaseException as exc:
                callback_errors.append(exc)
                return -1

        callback = _HOOK(intercept)
        noop = _HOOK()
        logits = np.empty(self.vocab_size, dtype=np.float32)
        for start in range(0, len(ids), self.n_batch):
            batch = ids[start:start + self.n_batch]
            final = start + len(batch) == len(ids)
            rc = self._lib.ob_eval(self._handle, batch.ctypes.data_as(_I), len(batch),
                                   mask if final else 0, callback if final and mask else noop,
                                   None, logits.ctypes.data_as(_F))
            if callback_errors:
                raise callback_errors[0]
            if rc != 0:
                raise RuntimeError(self._lib.ob_error(self._handle).decode("utf-8", errors="replace"))
            self.position += len(batch)
        if layers != captures.keys():
            raise RuntimeError(f"Missing residual callbacks: {sorted(layers - captures.keys())}")
        if not np.isfinite(logits).all():
            raise RuntimeError("Model produced nonfinite logits")
        return logits, captures
