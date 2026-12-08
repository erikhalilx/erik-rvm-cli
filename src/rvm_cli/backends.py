import os
import statistics
import time

from .deployment import MODELS
from .errors import CliError

TARGETS = {"fast": 288, "balanced": 480, "high": 768}
STATE_IN = tuple(f"r{index}i" for index in range(1, 5))
STATE_OUT = tuple(f"r{index}o" for index in range(1, 5))
OUTPUTS = ("fgr", "pha", *STATE_OUT)


def ratio_for(size, quality):
    return min(1.0, max(TARGETS[quality] / max(size), 32 / min(size)))


def candidates(requested, device, size, quality):
    if requested == "onnx-cpu":
        return ["onnx-cpu"]
    ratio = ratio_for(size, quality)
    matches = [
        name for name, asset in MODELS["models"].items()
        if device["coreml_available"] and asset.get("size") == list(size) and asset["ratio"] == ratio
    ]
    if requested == "coreml" and not matches:
        raise CliError(
            "UNSUPPORTED_BACKEND",
            "Core ML requires a native Apple Silicon Python and 1280×720 or 1920×1080 balanced input.",
            hint="Use --backend auto for other sizes or quality settings.",
        )
    return matches if requested == "coreml" else [*matches, "onnx-cpu"]


def runtime_for(model):
    return "onnx" if model == "onnx-cpu" else "coreml"


class OnnxCPU:
    name = "onnx-cpu"

    def __init__(self, path, ratio):
        import numpy as np
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        self.np = np
        self.ratio = np.array([ratio], dtype=np.float32)
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.initial = tuple(np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in STATE_IN)
        self.reset()

    def reset(self):
        self.states = self.initial

    def predict(self, rgb):
        frame = self.np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=self.np.float32)
        frame *= 1 / 255
        fg, alpha, *self.states = self.session.run(
            list(OUTPUTS), {"src": frame, "downsample_ratio": self.ratio, **dict(zip(STATE_IN, self.states))}
        )
        if not self.np.isfinite(fg).all() or not self.np.isfinite(alpha).all():
            raise ValueError("RVM returned non-finite pixels.")
        fg8 = (fg[0].transpose(1, 2, 0).clip(0, 1) * 255 + 0.5).astype(self.np.uint8)
        alpha8 = (alpha[0, 0].clip(0, 1) * 255 + 0.5).astype(self.np.uint8)
        return fg8, alpha8


class CoreML:
    name = "coreml"

    def __init__(self, path):
        import coremltools as ct
        import numpy as np
        from PIL import Image

        self.np, self.image = np, Image
        self.model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.ALL)
        inputs = self.model.get_spec().description.input
        shapes = {entry.name: tuple(entry.type.multiArrayType.shape) for entry in inputs}
        self.initial = tuple(np.zeros(shapes[name], dtype=np.float32) for name in STATE_IN)
        self.reset()

    def reset(self):
        self.states = self.initial

    def predict(self, rgb):
        result = self.model.predict({"src": self.image.fromarray(rgb), **dict(zip(STATE_IN, self.states))})
        self.states = tuple(result[name] for name in STATE_OUT)
        fg = self.np.asarray(result["fgr"].convert("RGB"))
        alpha = self.np.asarray(result["pha"].convert("L"))
        return fg, alpha


def open_backend(model, path, size, quality):
    try:
        return OnnxCPU(path, ratio_for(size, quality)) if model == "onnx-cpu" else CoreML(path)
    except Exception as exc:
        raise CliError("BACKEND_FAILED", f"Could not load {model}: {exc}", retryable=True) from exc


def predict(backend, rgb):
    try:
        foreground, alpha = backend.predict(rgb)
        if foreground.shape != rgb.shape or alpha.shape != rgb.shape[:2]:
            raise ValueError(f"Unexpected output shapes {foreground.shape}, {alpha.shape}.")
        return foreground, alpha
    except Exception as exc:
        raise CliError("BACKEND_FAILED", f"{backend.name} inference failed: {exc}", retryable=True) from exc


def test_backend(backend, size, frames=3, source=None):
    import numpy as np

    width, height = size
    if source is None:
        source = np.broadcast_to(np.linspace(0, 255, width, dtype=np.uint8)[None, :, None], (height, width, 3)).copy()
    samples = []
    first = None
    backend.reset()
    for index in range(frames):
        frame = np.roll(source, index * 2, axis=1)
        started = time.perf_counter()
        _, alpha = predict(backend, frame)
        samples.append(time.perf_counter() - started)
        states = tuple(np.array(state, copy=True) for state in backend.states)
        if any(
            state.ndim != 4 or state.shape[:2] != (1, channels) or not np.isfinite(state).all()
            for state, channels in zip(states, (16, 20, 40, 64), strict=True)
        ):
            raise CliError("BACKEND_FAILED", f"{backend.name} returned invalid recurrent state.")
        if index == 0:
            first = states
    if all(np.array_equal(start, end) for start, end in zip(first, states, strict=True)):
        raise CliError("BACKEND_FAILED", f"{backend.name} recurrent state did not evolve.")
    backend.reset()
    return {
        "frames": frames,
        "first_frame_ms": samples[0] * 1000,
        "median_frame_ms": statistics.median(samples[1:]) * 1000,
        "fps": (frames - 1) / sum(samples[1:]),
        "last_alpha_range": [int(alpha.min()), int(alpha.max())],
        "recurrent_state_valid": True,
    }
