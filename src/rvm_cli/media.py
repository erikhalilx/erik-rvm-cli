import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image

from .errors import CliError, invalid


@dataclass
class Video:
    width: int
    height: int
    rate: Fraction
    duration: Fraction | None

    @property
    def size(self):
        return self.width, self.height


@dataclass
class Sample:
    frame: av.VideoFrame
    time: Fraction
    duration: Fraction

    def rgb(self):
        try:
            pixels = self.frame.to_ndarray(format="rgb24")
        except (av.FFmpegError, ValueError) as exc:
            raise invalid(f"Could not convert frame to RGB: {exc}") from exc
        return np.ascontiguousarray(np.rot90(pixels, rotation(self.frame) // 90))


def rotation(frame):
    angle = frame.rotation % 360
    if angle not in {0, 90, 180, 270}:
        raise invalid(f"Unsupported display rotation: {angle} degrees.")
    return angle


def stream_for(container):
    for stream in container.streams.video:
        if not stream.disposition & av.stream.Disposition.attached_pic:
            return stream
    raise invalid("Input has no video stream.")


def inspect_video(path):
    try:
        with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
            stream = stream_for(container)
            rate = stream.average_rate or stream.guessed_rate or Fraction(30)
            first = next(container.decode(stream), None)
            if first is None:
                raise invalid("Input video has no decodable frames.")
            width, height = first.width, first.height
            if rotation(first) in {90, 270}:
                width, height = height, width
            if min(width, height) < 32:
                raise invalid("Video dimensions must each be at least 32 pixels.")
            duration = stream.duration * stream.time_base if stream.duration else None
            return Video(width, height, rate, duration)
    except (av.FFmpegError, OSError) as exc:
        raise invalid(f"Could not open local video {path}: {exc}") from exc


def decoded_samples(path, seek_time, rate):
    try:
        with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
            stream = stream_for(container)
            origin = stream.start_time * stream.time_base if stream.start_time is not None else None
            if seek_time > 0 and origin is not None:
                try:
                    container.seek(int((seek_time + origin) / stream.time_base), stream=stream)
                except av.FFmpegError:
                    pass
            previous_time = None
            previous_duration = 1 / rate
            for frame in container.decode(stream):
                if frame.pts is not None and frame.time_base:
                    presentation = frame.pts * frame.time_base
                    if origin is None:
                        origin = presentation
                    timestamp = presentation - origin
                else:
                    timestamp = previous_time + previous_duration if previous_time is not None else Fraction(0)
                if previous_time is not None and timestamp <= previous_time:
                    continue
                duration = frame.duration * frame.time_base if frame.duration and frame.time_base else 1 / rate
                previous_time, previous_duration = timestamp, duration
                yield Sample(frame, timestamp, duration)
    except (av.FFmpegError, OSError) as exc:
        raise invalid(f"Could not decode local video {path}: {exc}") from exc


@contextmanager
def staged_output(output, overwrite):
    fd, stage_file = tempfile.mkstemp(prefix=".rvm-", suffix=output.suffix, dir=output.parent)
    os.close(fd)
    staged = Path(stage_file)
    try:
        yield staged
        if overwrite:
            os.replace(staged, output)
        elif os.name == "nt":
            os.rename(staged, output)
        else:
            os.link(staged, output)
    except FileExistsError as exc:
        raise CliError("OUTPUT_EXISTS", f"Output already exists: {output}", hint="Use --overwrite to replace it.") from exc
    finally:
        staged.unlink(missing_ok=True)


class AlphaWebM:
    time_base = Fraction(1, 1000)

    def __init__(self, container, video):
        self.container = container
        self.stream = container.add_stream("libvpx-vp9", rate=video.rate)
        self.stream.width, self.stream.height = video.size
        self.stream.pix_fmt = "yuva420p"
        self.stream.time_base = self.time_base
        self.stream.codec_context.time_base = self.time_base
        self.stream.codec_context.thread_count = min(4, os.cpu_count() or 1)
        self.stream.options = {
            "crf": "24", "b": "0", "deadline": "realtime", "cpu-used": "5",
            "lag-in-frames": "0", "auto-alt-ref": "0",
        }
        self.last_tick = -1
        self.durations = {}

    def _mux(self, packets):
        for packet in packets:
            if packet.pts in self.durations:
                packet.duration = self.durations.pop(packet.pts)
            self.container.mux(packet)

    def write(self, rgba, timestamp, duration):
        tick = max(self.last_tick + 1, round(timestamp / self.time_base))
        frame = av.VideoFrame.from_ndarray(rgba, format="rgba").reformat(format="yuva420p")
        frame.pts = tick
        frame.time_base = self.time_base
        frame.duration = max(1, round((timestamp + duration) / self.time_base) - tick)
        self.durations[tick] = frame.duration
        self._mux(self.stream.encode(frame))
        self.last_tick = tick

    def finish(self):
        self._mux(self.stream.encode())


def verify_webm(path, expected_size):
    with av.open(str(path)) as container:
        stream = stream_for(container)
        decoder = av.CodecContext.create("libvpx-vp9", "r")
        for packet in container.demux(stream):
            for frame in decoder.decode(packet):
                alpha = any(component.is_alpha for component in frame.format.components)
                if alpha and (frame.width, frame.height) == expected_size:
                    return
                raise CliError("ENCODE_FAILED", "The first decoded WebM frame did not contain the expected alpha channel.")
    raise CliError("ENCODE_FAILED", "The encoded WebM could not be decoded.")


def write_png(path, rgba):
    Image.fromarray(rgba).save(path, format="PNG")
    with Image.open(path) as check:
        check.load()
        if check.mode != "RGBA":
            raise CliError("ENCODE_FAILED", "The encoded PNG has no alpha channel.")
