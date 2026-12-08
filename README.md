# rvm-cli

Local human video matting with Robust Video Matting MobileNetV3. Export a transparent PNG or VP9 Alpha WebM. Agents and scripts can consume progress and results as JSON Lines.

本地视频人像抠像 CLI。使用 Robust Video Matting MobileNetV3，输出透明 PNG 或 VP9 Alpha WebM。Agent 和脚本可通过 JSON Lines 读取进度和结果。

## Supported systems / 适用系统

| Operating system / 操作系统 | Architecture / 架构 | Backend / 推理后端 |
| --- | --- | --- |
| macOS | Apple Silicon (arm64) | Core ML FP16 for balanced 1280×720 and 1920×1080 landscape video, with ONNX Runtime CPU FP32 for other sizes and quality settings / 720p 和 1080p 横屏 balanced 档可使用 Core ML FP16，其余尺寸和档位使用 ONNX CPU FP32 |
| macOS 14 or later / macOS 14 及以上 | Intel (x86-64) | ONNX Runtime CPU FP32 |
| Windows 10 or 11 / Windows 10 或 11 | x64 (Intel/AMD) | ONNX Runtime CPU FP32 |

All platforms require **64-bit CPython 3.12**. On Apple Silicon, use native arm64 Python for Core ML and run `rvm-cli doctor --json` to check the local environment. On Windows, ONNX Runtime requires the [Microsoft Visual C++ x64 runtime](https://onnxruntime.ai/docs/install/). The CI matrix runs on macOS 15 (Apple Silicon and Intel) and Windows Server 2022 (x64).

所有平台都需要 **64 位 CPython 3.12**。Apple Silicon 使用原生 arm64 Python 启用 Core ML，可运行 `rvm-cli doctor --json` 检查本机环境。Windows 上的 ONNX Runtime 依赖 [Microsoft Visual C++ x64 运行库](https://onnxruntime.ai/docs/install/)。CI 分别运行于 macOS 15（Apple Silicon 和 Intel）以及 Windows Server 2022（x64）。

## Install from source / 源码安装

Download and unpack a source archive from the Releases page, or clone this repository. Run the following commands from the source directory. uv creates an isolated CLI environment.

从 Releases 页面下载并解压源码，或克隆本仓库。进入源码目录后运行以下命令。uv 会为 CLI 创建独立环境。

```sh
uv tool install --python 3.12 .
rvm-cli version --json
rvm-cli doctor --json
```

You can also install into an existing Python 3.12 environment with `python -m pip install .` and invoke the CLI with `python -m rvm_cli`. The runtime and official model weights are downloaded on demand. PyAV provides the required FFmpeg libraries through its wheels.

也可以在已有的 Python 3.12 环境中运行 `python -m pip install .`，并用 `python -m rvm_cli` 调用。运行库和官方权重按需下载。PyAV wheel 自带所需的 FFmpeg 库。

```sh
rvm-cli setup --allow-install --json
rvm-cli preview --input "speaker.mp4" --output "preview.png" --time 15 --allow-install --json
rvm-cli run --input "speaker.mp4" --output "speaker-alpha.webm" --start 12.5 --end 28 --allow-install --json
rvm-cli run --input "speaker.mp4" --output "second-pass.webm" --offline --json
```

JSON and non-interactive callers must pass `--allow-install` to authorize downloads. If an asset is missing, `SETUP_REQUIRED` includes the download plan. Interactive commands can display the plan and prompt for approval. Use `--offline` to disable downloads and prompts. Once the required assets are present, matting runs offline against local video files.

JSON 模式和非交互调用需显式传入 `--allow-install` 授权下载。缺少资源时，`SETUP_REQUIRED` 会附带下载计划。交互终端会显示计划并询问。用 `--offline` 禁用下载与询问。所需资源就绪后，CLI 可离线处理本地视频。

## Backend and quality / 后端与质量

`setup` prepares ONNX CPU by default. To preinstall a Core ML variant, run `rvm-cli setup --backend coreml --size 1280x720 --allow-install` and substitute `1920x1080` to prepare the other variant. With `--backend auto`, a matching Core ML variant is preferred on native Apple Silicon. When installation is unavailable or a recoverable Core ML failure occurs, the CLI can run the task from the start using ONNX CPU.

`setup` 默认准备 ONNX CPU。可用 `rvm-cli setup --backend coreml --size 1280x720 --allow-install` 预装 Core ML，另一变体需指定 `1920x1080`。在原生 Apple Silicon 上，`--backend auto` 优先选用匹配的 Core ML 变体。无法安装匹配资源或出现可恢复的 Core ML 错误时，CLI 可以改用 ONNX CPU 从头执行任务。

The default quality is `balanced`. The `fast`, `balanced` and `high` presets target an inference long edge of about 288, 480 and 768 pixels. The ratio is capped at 1, with a minimum inference short edge of 32 pixels. For 1080p this gives ratios of 0.15, 0.25 and 0.40. The output keeps the source pixel dimensions after rotation.

默认质量为 `balanced`。`fast`、`balanced` 和 `high` 对应约 288、480 和 768 像素的推理长边。下采样比例最大为 1，推理短边至少保留 32 像素。1080p 的三档比例分别是 0.15、0.25 和 0.40。输出保留旋转校正后的源像素尺寸。

```sh
rvm-cli benchmark --backend onnx-cpu --size 1920x1080 --frames 30 --json
```

On Apple Silicon, use `--backend coreml` to compare. The benchmark uses synthetic frames to check recurrent state and measure inference throughput. For full-task timing, see the `run` result.

在 Apple Silicon 上可改用 `--backend coreml` 对比。benchmark 使用合成画面检查循环状态和推理速度，完整任务的耗时见 `run` 结果。

## Timing and output / 时间与输出

- `run` selects frames whose presentation timestamps are in `[start,end)`. Omit `--end` to process through the end. Output starts at the first selected frame and preserves relative timestamps at 1 ms WebM precision.
  `run` 选择时间戳落在 `[start,end)` 的帧，省略 `--end` 则处理到视频结尾。首张输出帧从 0 开始，后续帧保留相对时间戳，WebM 精度为 1 毫秒。
- `preview` selects the frame covering the requested time. Both commands default to 0.75 s of warm-up. RVM carries four recurrent states across frames and resets them at sharp scene changes or large timestamp gaps. `--cut-threshold 0` disables scene-change detection.
  `preview` 选择覆盖指定时刻的帧。两条命令默认预热 0.75 秒。RVM 在连续帧间传递四组循环状态，遇到明显切镜或较大时间间隔时重置。用 `--cut-threshold 0` 关闭切镜检测。
- Outputs use straight alpha and 8-bit SDR. WebM has one video track, and PNG is RGBA. The CLI checks alpha by decoding the output. It handles display rotation in multiples of 90°. Use a VP9 Alpha-capable browser or renderer for compositing.
  输出使用 straight alpha 和 8 位 SDR。WebM 为单视频轨，PNG 为 RGBA。CLI 会回解检查 alpha，并支持 90° 倍数的显示旋转。合成时使用支持 VP9 Alpha 的浏览器或渲染器。
- Pass `--overwrite` to replace an existing file atomically. Matching source contents and processing settings can reuse a cached output. Pass `--no-cache` to skip the output cache.
  传入 `--overwrite` 可原子替换已有文件。相同源内容和处理参数可复用缓存产物，通过 `--no-cache` 跳过产物缓存。

## Agent protocol / Agent 调用协议

`--json` writes one JSON event per line to stdout. stderr carries diagnostics. Read `event` to distinguish progress and final status, then check the process exit code. Exit code 0 indicates success.

`--json` 模式每行输出一个 JSON 事件，诊断信息写入 stderr。按 `event` 区分进度与终态，并结合进程退出码判断。退出码 0 表示成功。

```jsonl
{"event":"progress","protocol_version":"1.0","phase":"matting","frames":40,"source_time":14.1}
{"event":"result","protocol_version":"1.0","status":"success","command":"run","backend":"onnx-cpu","output":"/work/speaker-alpha.webm","frames":40,"has_alpha":true,"audio_included":false}
```

Common error codes include `SETUP_REQUIRED` (exit 3), `INVALID_INPUT` (exit 2), `UNSUPPORTED_PLATFORM` (exit 4) and `CANCELLED` (exit 130). Other failures exit with code 1 and a stable error identifier such as `DOWNLOAD_FAILED`, `CHECKSUM_MISMATCH`, `BACKEND_FAILED`, `ENCODE_FAILED`, `OUTPUT_EXISTS` or `INSUFFICIENT_SPACE`.

常见错误包括 `SETUP_REQUIRED`（退出 3）、`INVALID_INPUT`（退出 2）、`UNSUPPORTED_PLATFORM`（退出 4）和 `CANCELLED`（退出 130）。其他错误退出 1，并给出稳定的错误标识，例如 `DOWNLOAD_FAILED`、`CHECKSUM_MISMATCH`、`BACKEND_FAILED`、`ENCODE_FAILED`、`OUTPUT_EXISTS` 或 `INSUFFICIENT_SPACE`。

## Cache, downloads and license / 缓存、下载与许可

The default cache is `~/Library/Caches/rvm-cli` on macOS and `%LOCALAPPDATA%/rvm-cli/cache` on Windows. Use `--cache-dir` or `RVM_CLI_CACHE_DIR` to change it and `rvm-cli cache inspect --json` to check its size. Self-test records use the system configuration directory, or the `config` directory under a custom cache. Set `RVM_CLI_CONFIG_DIR` to override the configuration path.

macOS 的默认缓存目录为 `~/Library/Caches/rvm-cli`，Windows 为 `%LOCALAPPDATA%/rvm-cli/cache`。用 `--cache-dir` 或 `RVM_CLI_CACHE_DIR` 修改位置，用 `rvm-cli cache inspect --json` 查看占用。自检记录存于系统配置目录，自定义缓存时存于其下的 `config` 目录。可用 `RVM_CLI_CONFIG_DIR` 单独指定配置路径。

Runtime wheels come from PyPI and model weights come from the official RVM release. Downloads are checked by size and SHA-256. The application source is GPL-3.0-only. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [RVM inference docs](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md)

运行库来自 PyPI，权重来自 RVM 官方 Release。CLI 会校验下载文件的长度及 SHA-256。本项目源码采用 GPL-3.0-only。[许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md) · [RVM 模型说明](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference_zh_Hans.md)
