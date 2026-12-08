import errno
import hashlib
import http.client
import importlib.resources
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import venv
from contextlib import contextmanager
from pathlib import Path

from .errors import CliError


def manifest(name):
    return json.loads(importlib.resources.files("rvm_cli").joinpath(name).read_text(encoding="utf-8"))


MODELS = manifest("models.json")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def cache_lock(path, timeout=600):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            def lock():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(handle, fcntl.LOCK_UN)

        deadline = time.monotonic() + timeout
        while True:
            try:
                lock()
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                if time.monotonic() >= deadline:
                    raise CliError("CACHE_BUSY", f"Timed out waiting for {path.name}.", retryable=True) from exc
                time.sleep(0.2)
        try:
            yield
        finally:
            unlock()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    staging = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def _check_space(path, minimum):
    free = shutil.disk_usage(path).free
    if free < minimum:
        raise CliError("INSUFFICIENT_SPACE", f"Need {minimum:,} free bytes at {path}; found {free:,}.")


def _download(asset, target, report):
    report("download", asset=asset["name"], total_bytes=asset["bytes"])
    request = urllib.request.Request(
        asset["url"], headers={"User-Agent": "rvm-cli", "Accept-Encoding": "identity"}
    )
    for attempt in range(2):
        digest = hashlib.sha256()
        count = 0
        try:
            with urllib.request.urlopen(request, timeout=45) as response, target.open("wb") as output:
                if response.url.split(":", 1)[0] != "https":
                    raise CliError("DOWNLOAD_FAILED", "Expected an HTTPS download.")
                while chunk := response.read1(1024 * 1024):
                    count += len(chunk)
                    if count > asset["bytes"]:
                        raise CliError("CHECKSUM_MISMATCH", f"Unexpected size for {asset['name']}.")
                    digest.update(chunk)
                    output.write(chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            if attempt == 0:
                continue
            raise CliError("DOWNLOAD_FAILED", f"Could not download {asset['name']}: {exc}", retryable=True) from exc
        if count == asset["bytes"] and digest.hexdigest() == asset["sha256"]:
            return
        if count == asset["bytes"] or attempt != 0:
            raise CliError("CHECKSUM_MISMATCH", f"Size or SHA-256 mismatch for {asset['name']}.", retryable=True)


class Deployment:
    def __init__(self, cache, config, info, report, authorize):
        self.cache = cache
        self.config = config
        self.info = info
        self.report = report
        self.authorize = authorize
        self.groups = manifest("runtimes.json").get(info["platform_tag"], {})
        self._activated = set()

    def runtime_path(self, group):
        lock = json.dumps(self.groups[group], sort_keys=True).encode()
        version = hashlib.sha256(lock).hexdigest()[:16]
        return self.cache / "runtime" / self.info["platform_tag"] / f"{group}-{version}"

    def model_path(self, identifier):
        return self.cache / "models" / MODELS["version"] / MODELS["models"][identifier]["name"]

    def runtime_ready(self, group):
        path = self.runtime_path(group)
        return (path / ".ready").is_file() and all(
            (path / package).is_dir() for package in self.groups[group]["imports"]
        )

    def model_status(self, identifier):
        asset = MODELS["models"][identifier]
        path = self.model_path(identifier)
        if not path.is_file():
            return "missing"
        try:
            return "ready" if path.stat().st_size == asset["bytes"] and sha256(path) == asset["sha256"] else "corrupt"
        except FileNotFoundError:
            return "missing"

    def plan(self, groups, identifier=None):
        assets = []
        for group in groups:
            if not self.runtime_ready(group):
                assets.extend(
                    dict(asset, target=str(self.runtime_path(group)))
                    for asset in self.groups[group]["wheels"]
                )
        if identifier and self.model_status(identifier) != "ready":
            asset = MODELS["models"][identifier]
            assets.append({
                **asset,
                "url": MODELS["source"] + asset["name"],
                "target": str(self.model_path(identifier)),
            })
        return {"download_bytes": sum(asset["bytes"] for asset in assets), "assets": assets}

    def prepare(self, groups, identifier=None):
        plan = self.plan(groups, identifier)
        if plan["assets"] and not self.authorize(plan):
            raise CliError(
                "SETUP_REQUIRED",
                "Local runtime or weights are missing or damaged.",
                hint="Run without --offline and with --allow-install to authorize this download.",
                plan=plan,
            )
        for group in groups:
            if group not in self._activated:
                if not self.runtime_ready(group):
                    path = self.runtime_path(group)
                    with cache_lock(path.with_suffix(".lock")):
                        if not self.runtime_ready(group):
                            self._install(group, path)
                sys.path.insert(0, str(self.runtime_path(group)))
                self._activated.add(group)
        if identifier is not None:
            return self._ensure_model(identifier)
        return None

    def _install(self, group, path):
        wheels = self.groups[group]["wheels"]
        _check_space(path.parent, 4 * sum(asset["bytes"] for asset in wheels) + 32 * 1024**2)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            stage = Path(directory)
            for asset in wheels:
                _download(asset, stage / asset["name"], self.report)
            self.report("install", runtime=group)
            bootstrap = stage / "bootstrap"
            try:
                venv.EnvBuilder(with_pip=True, symlinks=os.name != "nt").create(bootstrap)
                python = bootstrap / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                installed = stage / "packages"
                command = [
                    str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
                    "install", "--no-index", "--no-deps", "--no-compile", "--target", str(installed),
                    *(str(stage / asset["name"]) for asset in wheels),
                ]
                env = {key: value for key, value in os.environ.items() if not key.startswith("PIP_")}
                env["PIP_CONFIG_FILE"] = os.devnull
                result = subprocess.run(command, capture_output=True, env=env)
                if result.returncode:
                    raise RuntimeError(result.stderr.decode("utf-8", "replace").strip())
                (installed / ".ready").touch()
                if path.exists():
                    shutil.rmtree(path)
                os.replace(installed, path)
            except subprocess.CalledProcessError as exc:
                detail = exc.output.decode("utf-8", "replace").strip() if exc.output else str(exc)
                raise CliError("RUNTIME_INSTALL_FAILED", f"Could not bootstrap {group}: {detail}", retryable=True) from exc
            except (OSError, RuntimeError) as exc:
                raise CliError("RUNTIME_INSTALL_FAILED", f"Could not install {group}: {exc}", retryable=True) from exc

    def _ensure_model(self, identifier):
        path = self.model_path(identifier)
        if self.model_status(identifier) != "ready":
            with cache_lock(path.with_suffix(".lock")):
                if self.model_status(identifier) != "ready":
                    asset = MODELS["models"][identifier]
                    _check_space(path.parent, asset["bytes"])
                    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
                        staging = Path(directory) / asset["name"]
                        _download({**asset, "url": MODELS["source"] + asset["name"]}, staging, self.report)
                        os.replace(staging, path)
        return path
