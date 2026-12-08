import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rvm_cli.backends import candidates, ratio_for
from rvm_cli.deployment import Deployment
from rvm_cli.platforms import device


def cli(*args):
    process = subprocess.run(
        [sys.executable, "-m", "rvm_cli", *(str(arg) for arg in args), "--json"],
        capture_output=True, text=True, encoding="utf-8", timeout=180,
    )
    events = [json.loads(line) for line in process.stdout.splitlines()]
    if not events:
        raise AssertionError(process.stderr)
    return process.returncode, events[-1]


class ContractTest(unittest.TestCase):
    def test_version_and_invalid_arguments(self):
        code, event = cli("version")
        self.assertEqual(code, 0)
        self.assertEqual(event["protocol_version"], "1.0")
        self.assertEqual(event["event"], "result")
        code, event = cli("run", "--input", "in.mp4")
        self.assertEqual(code, 2)
        self.assertEqual(event["code"], "INVALID_INPUT")

    @unittest.skipUnless(device()["platform_tag"], "requires a supported deployment platform")
    def test_unauthorized_setup_has_no_cache_side_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "absent"
            code, event = cli("setup", "--cache-dir", cache, "--offline")
            self.assertEqual(code, 3)
            self.assertEqual(event["code"], "SETUP_REQUIRED")
            self.assertGreater(event["plan"]["download_bytes"], 0)
            self.assertFalse(cache.exists())

    @unittest.skipUnless(device()["platform_tag"], "requires a supported deployment platform")
    def test_corrupt_weights_need_authorized_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            deploy = Deployment(cache, cache / "config", device(), None, None)
            path = deploy.model_path("onnx-cpu")
            path.parent.mkdir(parents=True)
            path.write_bytes(b"not a model")
            code, event = cli("setup", "--cache-dir", cache, "--offline")
            self.assertEqual(code, 3)
            self.assertIn(str(path), [asset["target"] for asset in event["plan"]["assets"]])
            self.assertEqual(path.read_bytes(), b"not a model")

    def test_fixed_size_route_and_quality(self):
        info = {"coreml_available": True}
        self.assertEqual(candidates("auto", info, (1280, 720), "balanced"), ["coreml-720", "onnx-cpu"])
        for size, quality in [((720, 1280), "balanced"), ((1280, 720), "high"), ((1920, 1080), "fast")]:
            self.assertEqual(candidates("auto", info, size, quality), ["onnx-cpu"])
        self.assertEqual([ratio_for((1920, 1080), quality) for quality in ("fast", "balanced", "high")],
                         [0.15, 0.25, 0.40])


@unittest.skipUnless(os.environ.get("RVM_CLI_E2E_CACHE"), "requires a provisioned runtime")
class MediaTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(os.environ["RVM_CLI_E2E_CACHE"])
        deploy = Deployment(self.cache, self.cache / "config", device(), None, lambda _plan: False)
        deploy.prepare(("media",))
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def make_source(self, path, size, rotation=0):
        from fractions import Fraction

        import av
        import numpy as np

        width, height = size
        with av.open(str(path), "w", format="mp4") as container:
            stream = container.add_stream("mpeg4", rate=25)
            stream.width, stream.height = size
            stream.pix_fmt = "yuv420p"
            stream.codec_context.time_base = Fraction(1, 1000)
            for index, pts in enumerate((0, 40, 105, 180, 230)):
                rgb = np.zeros((height, width, 3), dtype=np.uint8)
                rgb[10:80, 25 + index:90 + index, :] = 160
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pts, frame.time_base = pts, Fraction(1, 1000)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        if rotation:
            # PyAV 16 reads display matrices but cannot set them when encoding.
            # Replace the identity matrix in the fixture's version-0 track header.
            data = bytearray(path.read_bytes())
            header = data.index(b"tkhd")
            self.assertEqual(data[header + 4], 0)
            matrix = (0, -65536, 0, 65536, 0, 0, 0, 0, 1073741824)
            struct.pack_into(">9i", data, header + 44, *matrix)
            path.write_bytes(data)

    def invoke(self, *args):
        return cli(*args, "--cache-dir", self.cache, "--offline")

    def test_offline_vfr_interval_preview_and_artifact_reuse(self):
        import av
        from PIL import Image

        source = self.root / "示例 竖屏.mp4"
        self.make_source(source, (160, 96), rotation=90)
        output = self.root / "cut.webm"
        command = ("run", "--input", source, "--start", "0.04", "--end", "0.23", "--backend", "onnx-cpu")
        code, result = self.invoke(*command, "--output", output)
        self.assertEqual(code, 0, result)
        self.assertEqual((result["width"], result["height"]), (96, 160))
        self.assertEqual(result["frames"], 3)
        self.assertTrue(result["has_alpha"])
        self.assertFalse(result["audio_included"])
        from rvm_cli.media import verify_webm

        verify_webm(output, (96, 160))
        with av.open(str(output)) as container:
            times = [
                round(float(packet.pts * packet.time_base), 3)
                for packet in container.demux(video=0) if packet.pts is not None
            ]
            self.assertEqual(times, [0, 0.065, 0.140])
            self.assertEqual(len(container.streams.audio), 0)

        second = self.root / "cached.WEBM"
        code, result = self.invoke(*command, "--output", second)
        self.assertEqual(code, 0, result)
        self.assertTrue(result["cache_hit"])
        self.assertEqual(output.read_bytes(), second.read_bytes())
        code, result = self.invoke(*command, "--output", second)
        self.assertEqual(result["code"], "OUTPUT_EXISTS")

        preview = self.root / "still.png"
        code, result = self.invoke("preview", "--input", source, "--output", preview, "--time", "0.13")
        self.assertEqual(code, 0, result)
        self.assertAlmostEqual(result["source_frame_time"], 0.105)
        with Image.open(preview) as image:
            self.assertEqual((image.mode, image.size), ("RGBA", (96, 160)))

    def test_invalid_interval_never_publishes_output(self):
        source = self.root / "empty-range.mp4"
        self.make_source(source, (160, 96))
        output = self.root / "should-not-exist.webm"
        code, result = self.invoke("run", "--input", source, "--output", output, "--start", "10", "--no-cache")
        self.assertEqual(code, 2, result)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".rvm-*")), [])

    @unittest.skipUnless(device()["coreml_available"], "requires native Apple Silicon")
    def test_offline_coreml_route(self):
        deploy = Deployment(self.cache, self.cache / "config", device(), None, None)
        if deploy.model_status("coreml-720") != "ready":
            self.skipTest("requires the Core ML 720p weight")
        source = self.root / "wide.mp4"
        self.make_source(source, (1280, 720))
        code, result = self.invoke("preview", "--input", source, "--output", self.root / "wide.png",
                                   "--time", "0.1", "--no-cache")
        self.assertEqual(code, 0, result)
        self.assertEqual(result["backend"], "coreml")
        self.assertAlmostEqual(result["downsample_ratio"], 0.375)


if __name__ == "__main__":
    unittest.main()
