import time
from contextlib import closing
from fractions import Fraction

import av
import numpy as np
from PIL import Image

from .backends import predict
from .errors import CliError, invalid
from .media import AlphaWebM, decoded_samples, verify_webm, write_png


class Sequence:
    def __init__(self, backend, video, cut_threshold):
        self.backend = backend
        self.video = video
        self.cut_threshold = cut_threshold
        self.previous = None
        self.previous_pts = None
        self.resets = 0
        self.backend.reset()

    def matte(self, sample):
        rgb = sample.rgb()
        if rgb.shape != (self.video.height, self.video.width, 3):
            raise invalid("Video dimensions or display orientation changed during decoding.")
        thumbnail = np.asarray(Image.fromarray(rgb).resize((32, 18), Image.Resampling.BOX), dtype=np.int16)
        if self.previous is not None:
            gap = sample.time - self.previous_pts > max(1, 4 / self.video.rate)
            cut = self.cut_threshold and np.abs(thumbnail - self.previous).mean() / 255 >= self.cut_threshold
            if cut or gap:
                self.backend.reset()
                self.resets += 1
        self.previous, self.previous_pts = thumbnail, sample.time
        foreground, alpha = predict(self.backend, rgb)
        return np.dstack((foreground, alpha))


def _lookahead(samples):
    previous = next(samples, None)
    if previous is None:
        return
    for sample in samples:
        yield previous, sample.time
        previous = sample
    yield previous, previous.time + previous.duration


def preview(args, video, backend, output):
    warm_start = max(0, args.time - args.warmup)
    seek_time = max(0, warm_start - Fraction(1, 1) / video.rate)
    sequence = Sequence(backend, video, args.cut_threshold)
    with closing(decoded_samples(args.input, seek_time, video.rate)) as samples:
        for sample, next_time in _lookahead(samples):
            if next_time <= warm_start or sample.time < 0:
                continue
            if sample.time > args.time:
                break
            rgba = sequence.matte(sample)
            if args.time < next_time:
                try:
                    write_png(output, rgba)
                except OSError as exc:
                    raise CliError("ENCODE_FAILED", f"Could not write PNG: {exc}") from exc
                return {
                    "source_frame_time": float(sample.time),
                    "frames": 1,
                    "state_resets": sequence.resets,
                }
    raise invalid("No source frame covers the requested preview time.")


def run(args, video, backend, output, report):
    warm_start = max(0, args.start - args.warmup)
    sequence = Sequence(backend, video, args.cut_threshold)
    first = None
    frames = 0
    duration = Fraction(0)
    last_report = time.monotonic()
    try:
        with av.open(str(output), "w", format="webm") as container:
            encoder = AlphaWebM(container, video)
            with closing(decoded_samples(args.input, warm_start, video.rate)) as samples:
                for sample, next_time in _lookahead(samples):
                    if sample.time < warm_start:
                        continue
                    if args.end is not None and sample.time >= args.end:
                        break
                    rgba = sequence.matte(sample)
                    if sample.time < args.start:
                        continue
                    if first is None:
                        first = sample.time
                    stop = min(next_time, args.end) if args.end is not None else next_time
                    encoder.write(rgba, sample.time - first, stop - sample.time)
                    frames += 1
                    duration = stop - first
                    now = time.monotonic()
                    if now - last_report >= 2:
                        report("matting", frames=frames, source_time=float(sample.time))
                        last_report = now
            if not frames:
                raise invalid("No frames have presentation timestamps in the requested interval.")
            encoder.finish()
        verify_webm(output, video.size)
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise CliError("ENCODE_FAILED", f"Could not encode VP9 Alpha: {exc}", retryable=True) from exc
    return {
        "source_first_frame_time": float(first),
        "duration": float(duration),
        "frames": frames,
        "state_resets": sequence.resets,
    }


def test_encoder():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        output = Path(directory) / "alpha.webm"
        from .media import Video

        video = Video(33, 35, Fraction(25), None)
        rgba = np.zeros((35, 33, 4), dtype=np.uint8)
        rgba[:, 16:, 3] = 180
        try:
            with av.open(str(output), "w", format="webm") as container:
                encoder = AlphaWebM(container, video)
                encoder.write(rgba, Fraction(0), Fraction(1, 25))
                encoder.finish()
            verify_webm(output, video.size)
            png = output.with_suffix(".png")
            write_png(png, rgba)
        except (av.FFmpegError, OSError, ValueError) as exc:
            raise CliError("ENCODE_FAILED", f"Media self-test failed: {exc}") from exc
