"""Regenerate the CPython 3.12 wheel manifest using PyPI release metadata."""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


GROUPS = {
    "media": {"av": "16.1.0", "numpy": "2.2.6", "Pillow": "12.2.0"},
    "shared": {
        "packaging": "25.0", "protobuf": "6.33.5", "sympy": "1.14.0", "mpmath": "1.3.0"
    },
    "onnx": {"onnxruntime": "1.23.2", "coloredlogs": "15.0.1", "humanfriendly": "10.0", "flatbuffers": "25.9.23"},
    "coreml": {
        "coremltools": "9.0", "attrs": "25.4.0", "cattrs": "25.3.0",
        "typing_extensions": "4.15.0", "tqdm": "4.67.1", "pyaml": "25.7.0", "PyYAML": "6.0.3",
    },
    "windows": {"pyreadline3": "3.5.4"},
}
IMPORTS = {
    "media": ["av", "numpy", "PIL"], "shared": ["packaging", "google", "sympy", "mpmath"],
    "onnx": ["onnxruntime", "coloredlogs", "humanfriendly", "flatbuffers"],
    "coreml": ["coremltools", "attrs", "cattrs", "tqdm", "pyaml", "yaml"],
}


def fetch(item):
    package, version = item
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30) as response:
        data = json.load(response)
    return package, data


def wheel_priority(filename, platform):
    if not filename.endswith(".whl"):
        return None
    _, python, abi, wheel_platform = filename[:-4].rsplit("-", 3)
    if not {"cp312", "py312", "py3"} & set(python.split(".")):
        if not (abi == "abi3" and python.startswith("cp3") and int(python[3:]) <= 12):
            return None
    if wheel_platform == "any":
        return 0
    if platform == "windows-x86_64":
        return 1 if "win_amd64" in wheel_platform.split(".") else None
    arch = platform.removeprefix("macos-")
    versions = []
    for tag in wheel_platform.split("."):
        prefix, *parts = tag.split("_")
        if prefix == "macosx" and "_".join(parts[2:]) in {arch, "universal2"}:
            version = tuple(map(int, parts[:2]))
            if version <= (14, 0):
                versions.append(100 * version[0] + version[1])
    return max(versions, default=None)


def lock_wheel(package, platform, data):
    wheels = []
    for entry in data[package]["urls"]:
        priority = wheel_priority(entry["filename"], platform)
        if priority is not None and not entry["yanked"]:
            wheels.append((priority, entry["filename"], entry))
    if not wheels:
        raise ValueError(f"No wheel for {package} on {platform}")
    _, filename, entry = max(wheels)
    return {
        "package": package, "version": data[package]["info"]["version"],
        "name": filename, "url": entry["url"], "bytes": entry["size"],
        "sha256": entry["digests"]["sha256"],
    }


def main():
    with ThreadPoolExecutor(max_workers=8) as pool:
        data = dict(pool.map(fetch, {key: val for group in GROUPS.values() for key, val in group.items()}.items()))
    manifest = {}
    for platform in ("macos-arm64", "macos-x86_64", "windows-x86_64"):
        runtime = {}
        for group in ("media", "shared", "onnx", "coreml"):
            if group == "coreml" and platform != "macos-arm64":
                continue
            packages = list(GROUPS[group])
            imports = list(IMPORTS[group])
            if group == "onnx" and platform == "windows-x86_64":
                packages.extend(GROUPS["windows"])
                imports.append("pyreadline3")
            runtime[group] = {"imports": imports, "wheels": [lock_wheel(pkg, platform, data) for pkg in packages]}
        manifest[platform] = runtime
    target = Path(__file__).resolve().parents[1] / "src/rvm_cli/runtimes.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for package, blob in data.items():
        print(package, blob["info"].get("requires_dist"))


if __name__ == "__main__":
    main()
