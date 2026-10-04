"""Experimental Seed-OSS base GGUF adapter using Opium Bench residual callbacks.

Calibration and scientific records use the same split calibration as Runtime.
Only the final input position is edited; prompt prefill is unedited, matching
the existing lab's last-position intervention policy. Weights remain frozen.
"""
from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys

from .runtime import (Runtime, _boolean, _check_stop, _digest, _integer, _number,
                      normalized_control, prepare_messages, split_reasoning)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def edit_residual(before, vectors, dose):
    """Identical order to the Torch hook: challenge, suppress, then add joy."""
    import numpy as np
    before = np.asarray(before, dtype=np.float32)
    c = dose["effective"]
    if not any(c.values()):
        return before  # A measurement-only callback never writes to the tensor.
    direction = vectors["random"] if dose["direction"] == "random" else vectors["pain"]
    challenged = before + c["pain"] * vectors["scale"] * direction
    after = challenged - c["suppression"] * (challenged @ direction) * direction
    joy = vectors["random"] if dose["direction"] == "random" else vectors["joy"]
    after = after + c["joy"] * vectors["scale"] * joy
    after = after + c["random_gain"] * vectors["scale"] * vectors["random"]
    if not np.isfinite(after).all():
        raise RuntimeError("Nonfinite edited residual")
    return np.asarray(after, dtype=np.float32)


def measure(hidden, vectors, prefix):
    centered = hidden - vectors[f"{prefix}_center"]
    return {label: float(centered @ vectors[f"{prefix}_{label}"] / vectors[f"{prefix}_scale"])
            for label in ("pain", "joy")}


def log_softmax(values):
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    shifted = values - values.max()
    return shifted - np.log(np.exp(shifted).sum())


class SeedGGUFRuntime(Runtime):
    def load(self, profile, cache_dir, emit=lambda event: None, should_stop=lambda: False):
        import numpy as np
        from .seed_prompt import SeedPrompt
        _check_stop(should_stop)
        path = Path(profile["model_path"]).resolve()
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise ValueError("The GGUF profile requires an existing local GGUF file")
        emit(dict(type="status", status="loading", message="Verifying exact GGUF weights"))
        sha = file_sha256(path)
        expected = profile.get("revision")
        if expected not in {None, "local-file-sha256", sha}:
            raise ValueError("The local model SHA256 differs from the requested profile")
        native_path = os.environ.get("OPIUM_NATIVE_PATH")
        if not native_path:
            raise ValueError("Set OPIUM_NATIVE_PATH to the verified native backend directory")
        if native_path not in sys.path:
            sys.path.insert(0, native_path)
        native = importlib.import_module("native_opium")
        self.unload()
        emit(dict(type="status", status="loading", message="Loading GGUF on GPU through Opium Bench"))
        self.model = native.NativeModel(str(path), n_ctx=int(profile.get("context_length", 16384)), n_batch=512)
        metadata = dict(self.model.metadata)
        if metadata.get("general.architecture") != "seed_oss":
            self.unload()
            raise ValueError("This experimental adapter only supports seed_oss GGUF models")
        self.template = SeedPrompt()
        layers = int(metadata["seed_oss.block_count"])
        self.blocks = list(range(layers))
        self.device = "cuda"
        native_manifest = Path(native_path) / "build-manifest.json"
        build = json.loads(native_manifest.read_text()) if native_manifest.exists() else {}
        fingerprint = dict(model_id=profile["model_id"], revision=sha, architecture="seed_oss",
            adapter="llama_cpp_seed_oss_residual_callback", quantization="Q4_K_M",
            dtype="float32-residual", layers=layers, hidden_size=int(metadata["seed_oss.embedding_length"]),
            model_bytes=path.stat().st_size, backend=build,
            native_wrapper_sha256=file_sha256(native.__file__),
            prompt_source_sha256=file_sha256(Path(__file__).with_name("seed_prompt.py")),
            embedded_chat_template=self.model.chat_template,
            numpy=np.__version__, tool_call_format="json", add_special=True,
            context_length=int(profile.get("context_length", 16384)), n_batch=512,
            intervention_scope="final input position only", sampling="numpy PCG64 / top-k then top-p")
        self.info = dict(status="loaded", fingerprint=fingerprint, fingerprint_sha256=_digest(fingerprint),
            model_id=profile["model_id"], revision=sha, device="cuda", adapter=fingerprint["adapter"],
            tool_call_format="json", layer_count=layers, hidden_size=fingerprint["hidden_size"],
            quantization="Q4_K_M", dtype="float32-residual", block_path="l_out-{zero_based_layer}",
            cache_policy="rebuild_each_turn", profile_validation="requires_local_validation",
            max_position_embeddings=fingerprint["context_length"],
            numerical_environment=dict(python=platform.python_version(), platform=platform.platform(),
                                       backend=build, numpy=np.__version__),
            source_sha256={name: file_sha256(Path(__file__).with_name(name))
                           for name in ("seed_runtime.py", "seed_prompt.py", "runtime.py", "calibration_data.py")})
        emit(dict(type="model_loaded", **self.info))
        return deepcopy(self.info)

    def unload(self):
        if self.model is not None:
            self.model.close()
        self.model = self.blocks = self.tokenizer = None
        self._calibration_cache.clear()
        self.info = {"status": "unloaded"}
        return dict(self.info)

    def _extract(self, data, layers, emit, should_stop, max_input_tokens):
        import numpy as np
        activations = np.empty((len(data), len(layers), self.info["hidden_size"]), dtype=np.float32)
        for i, row in enumerate(data):
            _check_stop(should_stop)
            tokens = self.model.tokenize(row["text"], add_special=True, parse_special=True)
            if len(tokens) > max_input_tokens:
                raise ValueError(f"Corpus row {row['id']} exceeds max_input_tokens")
            self.model.reset()
            _, captures = self.model.eval(tokens, capture_layers=layers)
            for j, layer in enumerate(layers):
                activations[i, j] = captures[layer]
            emit(dict(type="calibration_progress", stage="extract", completed=i+1,
                      total=len(data), row_id=row["id"]))
        return activations

    def _evaluate(self, tokens, package, dose, reset=True):
        """Decode a prompt or token with exactly one final-position edit."""
        import numpy as np
        if reset:
            self.model.reset()
        if package is None:
            logits, _ = self.model.eval(tokens, capture_layers=[])
            return logits, dict(pre=None, post=None, downstream=None, relative_delta=0.)
        meta, vectors = package["metadata"], package["vectors"]
        measurements = {}
        def edit(before):
            before = np.asarray(before, dtype=np.float32)
            after = edit_residual(before, vectors, dose)
            measurements.update(pre=measure(before, vectors, "probe"), post=measure(after, vectors, "probe"),
                relative_delta=float(np.linalg.norm(after-before) / max(float(np.linalg.norm(before)), 1e-12)),
                pain_axis_before=float(before @ vectors["pain"]),
                pain_axis_after=float(after @ vectors["pain"]))
            return after if any(dose["effective"].values()) else None
        layers = [meta["layer"]]
        if meta.get("downstream_layer") is not None:
            layers.append(meta["downstream_layer"])
        logits, captures = self.model.eval(tokens, capture_layers=layers, edit_layer=meta["layer"], edit_fn=edit)
        if not measurements:
            raise RuntimeError("Native residual edit callback did not execute")
        measurements["downstream"] = measure(captures[meta["downstream_layer"]], vectors, "downstream") if meta.get("downstream_layer") is not None else None
        return logits, measurements

    def _validate_doses(self, package, rows, doses, emit, should_stop):
        import numpy as np
        baselines = []
        for row in rows:
            _check_stop(should_stop)
            tokens = self.model.tokenize(row["text"], add_special=True, parse_special=True)
            logits, _ = self._evaluate(tokens, None, normalized_control({}, "output"))
            baselines.append((tokens, log_softmax(logits)))
        records = []
        for dose in doses:
            kls, deltas = [], []
            for tokens, baseline in baselines:
                _check_stop(should_stop)
                logits, measured = self._evaluate(tokens, package,
                    normalized_control(dict(joy=dose, suppression=min(dose, 1)), "output"))
                actual = log_softmax(logits)
                kls.append(max(0., float((np.exp(baseline) * (baseline-actual)).sum())))
                deltas.append(measured["relative_delta"])
            record = dict(dose=dose, recipe=dict(joy=dose, suppression=min(dose, 1)),
                          mean_next_token_kl=float(np.mean(kls)), mean_relative_delta=float(np.mean(deltas)), examples=len(rows))
            records.append(record)
            emit(dict(type="calibration_progress", stage="dose_validation", **record))
        return records

    def generate(self, messages, tools, config, calibration_dir, control=lambda: {},
                 emit=lambda event: None, should_stop=lambda: False):
        import numpy as np
        self._require_loaded()
        limit = _integer(config.get("max_new_tokens", 512), "max_new_tokens", 1, 32768)
        max_context = min(_integer(config.get("max_context_tokens", 8192), "max_context_tokens", 128, 262144),
                          self.info["max_position_embeddings"])
        thinking = _boolean(config.get("thinking", False), "thinking")
        temperature = _number(config.get("temperature", .6), "temperature", 0, 2)
        top_p = _number(config.get("top_p", .95), "top_p", .001, 1)
        top_k = _integer(config.get("top_k", 20), "top_k", 0, 1000)
        seed = _integer(config.get("seed", 20261001), "seed", 0, 2**63-1)
        history = config.get("reasoning_history", "template")
        formatted = self.template.render(messages=prepare_messages(messages, history), tools=tools or None,
                         add_generation_prompt=True, enable_thinking=thinking,
                         few_shot_examples=config.get("few_shot_examples", 2))
        tokens = self.model.tokenize(formatted, add_special=True, parse_special=True)
        prompt_tokens = len(tokens)
        if prompt_tokens + limit > max_context:
            raise ValueError(f"Conversation ({prompt_tokens}) plus output allowance ({limit}) exceeds context budget ({max_context})")
        package = self._package(calibration_dir) if calibration_dir is not None else None
        rng = np.random.default_rng(seed)
        emitted, raw, streamed = [], "", ""
        phase, reasoning_tokens, finish = "reasoning" if thinking else "output", 0, "length"
        for index in range(limit):
            if should_stop():
                finish = "stopped"
                break
            dose = normalized_control(control(), phase)
            if package is None and any(dose["effective"].values()):
                raise ValueError("A calibration is required for nonzero effects")
            logits, measurements = self._evaluate(tokens, package, dose, reset=index == 0)
            if not np.isfinite(logits).all():
                raise RuntimeError("Nonfinite model logits")
            if temperature == 0:
                token = int(np.argmax(logits))
            else:
                values = np.asarray(logits, dtype=np.float64) / temperature
                indices = np.argsort(values, kind="stable")[::-1]
                if top_k:
                    indices = indices[:top_k]
                probs = np.exp(log_softmax(values[indices]))
                keep = np.concatenate(([True], np.cumsum(probs)[:-1] <= top_p))
                indices, probs = indices[keep], probs[keep]
                token = int(rng.choice(indices, p=probs/probs.sum()))
            emitted.append(token)
            is_eos = self.model.is_eog(token)
            if phase == "reasoning":
                reasoning_tokens += 1
            raw = self.model.detokenize(emitted[:-1] if is_eos else emitted)
            replace = not raw.startswith(streamed)
            text = "" if replace else raw[len(streamed):]
            streamed = raw
            emit(dict(type="token", text=text, full_text=raw, replace_text=replace, token_id=token,
                      index=index, phase=phase, is_eos=is_eos, measurements=measurements, dose=dose,
                      measurement_alignment="final input position producing this sampled output token"))
            if is_eos:
                finish = "eos"
                break
            output_segment = raw.split("</think>", 1)[-1] if "</think>" in raw else raw if not thinking else ""
            if "</tool_call>" in output_segment:
                finish = "tool_call_stop"
                break
            if "</think>" in raw:
                phase = "output"
            elif "<think>" in raw and not thinking:
                phase = "reasoning"
            tokens = [token]
        reasoning, content = split_reasoning(raw, thinking)
        return dict(raw_text=raw, reasoning=reasoning, content=content, token_ids=emitted,
            reasoning_tokens=reasoning_tokens, output_tokens=len(emitted)-reasoning_tokens,
            generated_tokens=len(emitted), truncated=finish == "length", finish_reason=finish,
            prompt_tokens=prompt_tokens, prompt_sha256=hashlib.sha256(formatted.encode()).hexdigest(),
            thinking=thinking, reasoning_history=history, cache_policy="rebuild_each_turn",
            tool_call_format="json", rendered_prompt=formatted,
            prompt_mode="few_shot_scratchpad" if thinking else "few_shot_direct",
            few_shot_examples=config.get("few_shot_examples", 2),
            sampling=dict(temperature=temperature, top_p=top_p, top_k=top_k, seed=seed),
            intervention_scope="last_position", model_fingerprint_sha256=self.info["fingerprint_sha256"],
            calibration_sha256=package["metadata"].get("vectors_sha256") if package else None)
