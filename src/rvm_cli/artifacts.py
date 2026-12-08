import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import __version__
from .deployment import cache_lock, sha256, write_json


class Artifacts:
    def __init__(self, root, args, model_hash):
        self.root = root
        self.fingerprint = None
        if not args.no_cache:
            fields = {
                name: str(getattr(args, name))
                for name in ("command", "quality", "format", "warmup", "cut_threshold", "start", "end", "time")
                if hasattr(args, name)
            }
            fields.update(source_sha256=sha256(args.input), model_sha256=model_hash, tool_version=__version__)
            self.fingerprint = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()

    def restore(self, target):
        if self.fingerprint is None:
            return None
        entry = self.root / self.fingerprint
        try:
            info = json.loads((entry / "result.json").read_text(encoding="utf-8"))
            source = (entry / "output").with_suffix(target.suffix.lower())
            if sha256(source) == info["sha256"]:
                shutil.copyfile(source, target)
                return info["result"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def store(self, source, result):
        if self.fingerprint is None:
            return
        entry = self.root / self.fingerprint
        self.root.mkdir(parents=True, exist_ok=True)
        # Concurrent hosts can process the same job. Only publication is serialized.
        with cache_lock(entry.with_suffix(".lock")):
            cached = (entry / "output").with_suffix(source.suffix.lower())
            try:
                info = json.loads((entry / "result.json").read_text(encoding="utf-8"))
                if sha256(cached) == info["sha256"]:
                    return
            except (OSError, ValueError, KeyError, TypeError):
                pass
            with tempfile.TemporaryDirectory(dir=self.root) as directory:
                staged = Path(directory) / "entry"
                staged.mkdir()
                output = (staged / "output").with_suffix(source.suffix.lower())
                shutil.copyfile(source, output)
                write_json(staged / "result.json", {"sha256": sha256(output), "result": result})
                if entry.exists():
                    saved = Path(directory) / "previous"
                    os.replace(entry, saved)
                os.replace(staged, entry)
