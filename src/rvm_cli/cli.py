import argparse
import errno
import io
import json
import os
import re
import shutil
import signal
import sys
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from . import PROTOCOL_VERSION, __version__
from .backends import TARGETS, candidates, open_backend, ratio_for, runtime_for, test_backend
from .deployment import MODELS, Deployment, write_json
from .errors import CliError, invalid
from .platforms import device, peak_memory_bytes, require_supported, roots


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise invalid(message)


def _timestamp(value):
    if not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", value, re.ASCII):
        raise argparse.ArgumentTypeError("expected a non-negative number of seconds")
    return Fraction(value)


def _size(value):
    match = re.fullmatch(r"(\d{2,5})[xX](\d{2,5})", value, re.ASCII)
    if not match or min(map(int, match.groups())) < 32:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, each at least 32")
    return tuple(map(int, match.groups()))


def _cut_threshold(value):
    result = _timestamp(value)
    if result > 1:
        raise argparse.ArgumentTypeError("expected a number between 0 and 1")
    return float(result)


def _frames(value):
    result = int(value)
    if not 3 <= result <= 300:
        raise argparse.ArgumentTypeError("expected 3–300 frames")
    return result


def _common(parser, *, child=False):
    for flag in ("--json", "--allow-install", "--offline"):
        parser.add_argument(flag, action="store_true", default=argparse.SUPPRESS if child else False)
    parser.add_argument("--cache-dir", type=Path, default=argparse.SUPPRESS if child else None)


def _parser():
    parser = Parser(prog="rvm-cli", description="Local recurrent video matting for macOS and Windows.")
    _common(parser)
    parser.add_argument("--version", action="store_true")
    subparsers = parser.add_subparsers(dest="command")
    descriptions = {
        "version": "Print application and protocol versions",
        "doctor": "Inspect platform, installed assets and saved self-tests",
        "setup": "Install and self-test one backend",
        "run": "Export a video interval to VP9 WebM Alpha",
        "preview": "Export a transparent PNG at a source time",
        "benchmark": "Measure inference throughput and validate recurrent state",
        "cache": "Inspect local cache sizes",
    }
    for name, description in descriptions.items():
        sub = subparsers.add_parser(name, help=description, description=description)
        _common(sub, child=True)
        if name in {"setup", "run", "preview", "benchmark"}:
            sub.add_argument("--backend", choices=("auto", "onnx-cpu", "coreml"), default="auto")
            sub.add_argument("--quality", choices=TARGETS, default="balanced")
        if name in {"setup", "benchmark"}:
            sub.add_argument("--size", type=_size, metavar="WIDTHxHEIGHT")
        if name == "benchmark":
            sub.add_argument("--frames", type=_frames, default=12)
        if name in {"run", "preview"}:
            sub.add_argument("--input", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--warmup", type=_timestamp, default=Fraction(3, 4))
            sub.add_argument("--cut-threshold", type=_cut_threshold, default=0.28)
            sub.add_argument("--overwrite", action="store_true")
            sub.add_argument("--no-cache", action="store_true")
            if name == "run":
                sub.add_argument("--start", type=_timestamp, default=Fraction(0))
                sub.add_argument("--end", type=_timestamp)
                sub.add_argument("--format", choices=("webm-alpha",), default="webm-alpha")
            else:
                sub.add_argument("--time", type=_timestamp, required=True)
                sub.add_argument("--format", choices=("png",), default="png")
        if name == "cache":
            sub.add_argument("action", choices=("inspect",))
    return parser


@contextmanager
def _protocol_output(json_mode):
    if not json_mode or not hasattr(sys.stdout, "fileno"):
        yield sys.stdout
        return
    sys.stdout.flush()
    try:
        stdout_fd, stderr_fd = sys.stdout.fileno(), sys.stderr.fileno()
    except (OSError, io.UnsupportedOperation):
        yield sys.stdout
        return
    with os.fdopen(os.dup(stdout_fd), "w", encoding="utf-8", newline="\n") as protocol:
        os.dup2(stderr_fd, stdout_fd)
        try:
            yield protocol
        finally:
            sys.stdout.flush()
            os.dup2(protocol.fileno(), stdout_fd)


class Reporter:
    def __init__(self, output, json_mode):
        self.output = output
        self.json_mode = json_mode

    def progress(self, phase, **fields):
        self._event("progress", phase=phase, **fields)

    def result(self, **fields):
        self._event("result", status="success", **fields)

    def error(self, error):
        self._event(
            "error", status="error", code=error.code, message=str(error),
            retryable=error.retryable, hint=error.hint, **error.details,
        )

    def _event(self, event, **fields):
        if self.json_mode:
            data = {"event": event, "protocol_version": PROTOCOL_VERSION, **fields}
            print(json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")), file=self.output, flush=True)
        elif event == "progress":
            print(f"[{fields['phase']}]", " ".join(f"{key}={val}" for key, val in fields.items() if key != "phase"),
                  file=sys.stderr, flush=True)
        else:
            stream = sys.stderr if event == "error" else self.output
            print(json.dumps(fields, ensure_ascii=True, indent=2), file=stream, flush=True)


def _authorizer(args, reporter):
    def authorize(plan):
        if args.offline:
            return False
        if args.allow_install:
            return True
        if reporter.json_mode or not sys.stdin.isatty() or not sys.stderr.isatty():
            return False
        print(json.dumps(plan, ensure_ascii=True, indent=2), file=sys.stderr)
        print("Download and install these assets into the local RVM cache? [y/N] ", file=sys.stderr, end="", flush=True)
        return sys.stdin.readline().strip().lower() in {"y", "yes"}

    return authorize


def _selftest_path(deploy, model):
    return deploy.config / "selftests" / deploy.info["platform_tag"] / f"{model}.json"


def _read_selftest(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _selftest(deploy, model, backend, *, force=False):
    test_size = tuple(MODELS["models"][model].get("size", (320, 180)))
    stamp = {
        "version": __version__,
        "os": deploy.info["os_version"],
        "device": deploy.info["native_arch"],
        "cores": deploy.info["logical_cpus"],
        "python": deploy.info["python"],
        "model_sha256": MODELS["models"][model]["sha256"],
        "runtime": [deploy.runtime_path(group).name for group in ("media", "shared", runtime_for(model))],
    }
    path = _selftest_path(deploy, model)
    previous = _read_selftest(path)
    if not force and previous.get("stamp") == stamp and isinstance(previous.get("result"), dict):
        return previous["result"]
    from .pipeline import test_encoder

    deploy.report("self_test", backend=backend.name, width=test_size[0], height=test_size[1])
    original_ratio = getattr(backend, "ratio", None)
    if original_ratio is not None:
        backend.ratio = backend.np.array([ratio_for(test_size, "balanced")], dtype=backend.np.float32)
    try:
        result = test_backend(backend, test_size)
        test_encoder()
    finally:
        if original_ratio is not None:
            backend.ratio = original_ratio
    write_json(path, {"stamp": stamp, "result": result})
    return result


def _doctor(deploy):
    report = {
        "device": deploy.info,
        "cache_dir": str(deploy.cache),
        "config_dir": str(deploy.config),
        "supported": bool(deploy.groups),
        "runtime": {},
        "models": {},
    }
    if deploy.groups:
        for group in deploy.groups:
            path = deploy.runtime_path(group)
            report["runtime"][group] = {"ready": deploy.runtime_ready(group), "path": str(path)}
        for model, asset in MODELS["models"].items():
            if model != "onnx-cpu" and not deploy.info["coreml_available"]:
                continue
            report["models"][model] = {
                "state": deploy.model_status(model), "path": str(deploy.model_path(model)),
                "sha256": asset["sha256"], "self_test": _read_selftest(_selftest_path(deploy, model)).get("result"),
                "install_plan": deploy.plan(("media", "shared", runtime_for(model)), model),
            }
    return report


def _cache_inspect(deploy):
    paths = {}
    for group in ("models", "runtime", "artifacts"):
        folder = deploy.cache / group
        paths[group] = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
    free = next((shutil.disk_usage(path).free for path in (deploy.cache, *deploy.cache.parents) if path.exists()), None)
    return {"cache_dir": str(deploy.cache), "bytes": paths, "free_bytes": free}


def _paths(args):
    args.input = args.input.expanduser().resolve()
    output = args.output.expanduser().absolute()
    args.output = output.parent.resolve() / output.name
    if not args.input.is_file():
        raise invalid(f"Input is not a local file: {args.input}")
    suffix = ".webm" if args.command == "run" else ".png"
    if args.output.suffix.lower() != suffix:
        raise invalid(f"Output must use the {suffix} extension.")
    if not args.output.parent.is_dir():
        raise invalid(f"Output directory does not exist: {args.output.parent}")
    if args.output.resolve() == args.input or (args.output.exists() and args.output.samefile(args.input)):
        raise invalid("Input and output must refer to different files.")
    if args.output.is_dir() or (args.output.exists() and not args.overwrite):
        raise CliError("OUTPUT_EXISTS", f"Output already exists: {args.output}", hint="Use --overwrite to replace a file.")
    if args.command == "run" and args.end is not None and args.end <= args.start:
        raise invalid("--end must be greater than --start.")


def _usable_models(deploy, args, size):
    models = candidates(args.backend, deploy.info, size, args.quality)
    no_prompt = args.json or args.offline or not sys.stdin.isatty() or not sys.stderr.isatty()
    if len(models) == 2 and no_prompt and (not args.allow_install or args.offline):
        preferred = deploy.plan(("coreml",), models[0])
        cpu = deploy.plan(("onnx",), "onnx-cpu")
        if preferred["assets"] and not cpu["assets"]:
            reason = {
                "model_variant": models[0], "code": "SETUP_REQUIRED",
                "message": "The matching Core ML assets require installation authorization.",
            }
            deploy.report("fallback", to_backend="onnx-cpu", **reason)
            return ["onnx-cpu"], [reason]
    return models, []


def _matte(args, deploy, model, backend, video):
    from . import pipeline
    from .artifacts import Artifacts
    from .media import staged_output

    asset = MODELS["models"][model]
    cache = Artifacts(deploy.cache / "artifacts", args, asset["sha256"])
    with staged_output(args.output, args.overwrite) as staged:
        details = cache.restore(staged)
        cache_hit = details is not None
        if not cache_hit:
            if args.command == "run":
                details = pipeline.run(args, video, backend, staged, deploy.report)
            else:
                details = pipeline.preview(args, video, backend, staged)
            try:
                cache.store(staged, details)
            except OSError as exc:
                deploy.report("cache_skipped", reason=str(exc))
    return {
        **details, "output": str(args.output), "format": args.format, "cache_hit": cache_hit,
        "has_alpha": True, "alpha_mode": "straight", "audio_included": False,
    }


def _run_backend(deploy, args, size, video):
    models, fallback = _usable_models(deploy, args, size)
    for index, model in enumerate(models):
        try:
            path = deploy.prepare(("media", "shared", runtime_for(model)), model)
            backend = open_backend(model, path, size, args.quality)
            self_test = _selftest(deploy, model, backend, force=args.command == "setup")
            if args.command == "setup":
                extra = {"self_test": self_test, "model_path": str(path)}
            elif args.command == "benchmark":
                extra = {**test_backend(backend, size, frames=args.frames), "peak_memory_bytes": peak_memory_bytes()}
            else:
                extra = _matte(args, deploy, model, backend, video)
            return {
                **extra, "backend": backend.name, "model": "rvm_mobilenetv3",
                "model_version": MODELS["version"], "model_variant": model,
                "width": size[0], "height": size[1], "quality": args.quality,
                "downsample_ratio": ratio_for(size, args.quality), "fallback": fallback,
            }
        except CliError as exc:
            if index == len(models) - 1 or exc.code not in {
                "BACKEND_FAILED", "CHECKSUM_MISMATCH", "DOWNLOAD_FAILED", "RUNTIME_INSTALL_FAILED", "SETUP_REQUIRED"
            }:
                if fallback:
                    exc.details["fallback"] = fallback
                raise
            reason = {"model_variant": model, "code": exc.code, "message": str(exc)}
            fallback.append(reason)
            deploy.report("fallback", to_backend="onnx-cpu", **reason)


def _execute(args, reporter):
    if args.version or args.command == "version":
        return {"version": __version__}
    if not args.command:
        raise invalid("A command is required. See rvm-cli --help.")
    if args.offline and args.allow_install:
        raise invalid("--offline and --allow-install cannot be used together.")
    info = device()
    cache, config = roots(args.cache_dir)
    deploy = Deployment(cache, config, info, reporter.progress, _authorizer(args, reporter))
    if args.command == "doctor":
        return _doctor(deploy)
    if args.command == "cache":
        return _cache_inspect(deploy)
    require_supported(info)
    if getattr(args, "backend", None) == "coreml" and not info["coreml_available"]:
        raise CliError("UNSUPPORTED_BACKEND", "Core ML requires native Apple Silicon.")
    video = None
    if args.command in {"run", "preview"}:
        _paths(args)
        if args.backend == "onnx-cpu" or not info["coreml_available"]:
            deploy.prepare(("media", "shared", "onnx"), "onnx-cpu")
        else:
            deploy.prepare(("media",))
        from .media import inspect_video

        video = inspect_video(args.input)
        size = video.size
    else:
        size = args.size or ((1280, 720) if args.backend == "coreml" else (320, 180))
    return _run_backend(deploy, args, size, video)


EXIT_CODES = {"INVALID_INPUT": 2, "SETUP_REQUIRED": 3, "UNSUPPORTED_PLATFORM": 4, "CANCELLED": 130}


def _cancel(_signum, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--json" in arguments and not any(arg in {"-h", "--help"} for arg in arguments)
    with _protocol_output(json_mode) as output:
        reporter = Reporter(output, json_mode)
        started = time.monotonic()
        try:
            args = _parser().parse_args(arguments)
            previous = signal.signal(signal.SIGTERM, _cancel)
            try:
                result = _execute(args, reporter)
            finally:
                signal.signal(signal.SIGTERM, previous)
            reporter.result(command=args.command or "version", processing_seconds=time.monotonic() - started, **result)
            return 0
        except KeyboardInterrupt:
            error = CliError("CANCELLED", "Operation cancelled.")
        except CliError as exc:
            error = exc
        except ImportError as exc:
            error = CliError("RUNTIME_LOAD_FAILED", str(exc), hint="Check the managed runtime and platform prerequisites.")
        except OSError as exc:
            code = "INSUFFICIENT_SPACE" if exc.errno == errno.ENOSPC else "IO_ERROR"
            error = CliError(code, str(exc))
        except Exception as exc:
            error = CliError("INTERNAL_ERROR", f"{type(exc).__name__}: {exc}")
        reporter.error(error)
        return EXIT_CODES.get(error.code, 1)
