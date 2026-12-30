"""Day 18: Backpressure-Aware Queue, Adaptive FPS Throttler & Stream Telemetry.

Protects the WebSocket thermal streamer from slow WebGL clients using a bounded
drop-oldest frame queue, deadline-based FPS pacing, automatic uint16 quantization
under queue congestion, and live throughput telemetry.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Deque, Literal
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import ThermalFieldFrameSchema
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import load_cad_mesh
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import normalize_for_pinn_and_threejs
from aerotwin_data_meshing.day_07_boundary_surface_tagging import tag_blade_boundary_surfaces
from aerotwin_data_meshing.day_13_thermal_field_serializer import serialize_thermal_frame_binary
from aerotwin_data_meshing.day_16_fastapi_thermal_rest_api import AeroTwinStreamState


@dataclass(frozen=True)
class BackpressureConfig:
    """Configuration for bounded streaming queue and adaptive FPS throttling."""

    max_queue_depth: int = 4
    target_fps: float = 30.0
    min_fps: float = 5.0
    drop_policy: Literal["drop_oldest", "drop_newest"] = "drop_oldest"
    adaptive_quantize_threshold: float = 0.5

    def validate(self) -> None:
        if self.max_queue_depth < 1:
            raise ValueError("max_queue_depth must be >= 1.")
        if self.target_fps <= 0.0 or self.min_fps <= 0.0 or self.min_fps > self.target_fps:
            raise ValueError("Require 0 < min_fps <= target_fps.")


@dataclass
class StreamTelemetry:
    """Live runtime metrics for Mid-Review WebSocket thermal streaming."""

    frames_enqueued: int = 0
    frames_sent: int = 0
    frames_dropped: int = 0
    bytes_sent: int = 0
    adaptive_quantized_frames: int = 0
    total_encode_ms: float = 0.0
    start_time_s: float = 0.0

    @property
    def avg_encode_ms(self) -> float:
        return self.total_encode_ms / max(self.frames_sent, 1)

    @property
    def drop_rate(self) -> float:
        return self.frames_dropped / max(self.frames_enqueued, 1)


class BackpressureFrameThrottler:
    """Bounded async frame buffer ensuring WebGL clients always receive fresh states."""

    def __init__(self, config: BackpressureConfig | None = None) -> None:
        self.config = config or BackpressureConfig()
        self.config.validate()
        self._buffer: Deque[ThermalFieldFrameSchema] = deque()
        self._event = asyncio.Event()
        self.telemetry = StreamTelemetry(start_time_s=time.perf_counter())
        self._last_emit_s = 0.0

    @property
    def queue_occupancy(self) -> float:
        return len(self._buffer) / self.config.max_queue_depth

    def enqueue(self, frame: ThermalFieldFrameSchema) -> bool:
        """Push a new thermal frame, applying drop-oldest or drop-newest when full."""
        frame.validate()
        self.telemetry.frames_enqueued += 1
        if len(self._buffer) >= self.config.max_queue_depth:
            self.telemetry.frames_dropped += 1
            if self.config.drop_policy == "drop_oldest":
                self._buffer.popleft()
                self._buffer.append(frame)
            else:
                return False
        else:
            self._buffer.append(frame)
        self._event.set()
        return True

    def current_target_interval_s(self) -> float:
        """Scale frame interval between target_fps and min_fps based on queue fullness."""
        occ = self.queue_occupancy
        fps = self.config.target_fps - occ * (self.config.target_fps - self.config.min_fps)
        return 1.0 / max(fps, self.config.min_fps)

    async def next_encoded_packet(self, timeout_s: float = 1.0) -> bytes | None:
        """Wait for next frame, enforce FPS pacing, and adaptively quantize under load."""
        if not self._buffer:
            self._event.clear()
            try:
                await asyncio.wait_for(self._event.wait(), timeout=timeout_s)
            except asyncio.TimeoutError:
                return None

        now = time.perf_counter()
        min_interval = self.current_target_interval_s()
        elapsed = now - self._last_emit_s
        if self._last_emit_s > 0.0 and elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)

        if not self._buffer:
            return None
        use_quantize = self.queue_occupancy >= self.config.adaptive_quantize_threshold
        frame = self._buffer.popleft()
        if not self._buffer:
            self._event.clear()

        t0 = time.perf_counter()
        payload = serialize_thermal_frame_binary(frame, quantize_temp_u16=use_quantize)
        encode_ms = (time.perf_counter() - t0) * 1000.0

        self._last_emit_s = time.perf_counter()
        self.telemetry.frames_sent += 1
        self.telemetry.bytes_sent += len(payload)
        self.telemetry.total_encode_ms += encode_ms
        if use_quantize:
            self.telemetry.adaptive_quantized_frames += 1
        return payload


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        state = AeroTwinStreamState(norm, tagged)

        cfg = BackpressureConfig(max_queue_depth=3, target_fps=120.0, min_fps=20.0, adaptive_quantize_threshold=0.6)
        throttler = BackpressureFrameThrottler(cfg)

        async def _sim_stream() -> None:
            # Burst 12 frames faster than slow consumer to exercise drop_oldest + quantization
            for i in range(12):
                throttler.enqueue(state.get_frame(i * 0.8))
            sent_packets = []
            while throttler.queue_occupancy > 0.0:
                pkt = await throttler.next_encoded_packet(timeout_s=0.1)
                if pkt is not None:
                    sent_packets.append(pkt)
            assert throttler.telemetry.frames_enqueued == 12
            assert throttler.telemetry.frames_dropped == 9
            assert throttler.telemetry.frames_sent == 3
            assert throttler.telemetry.adaptive_quantized_frames >= 1
            print(
                f"[Day 18] OK | enqueued={throttler.telemetry.frames_enqueued} "
                f"sent={throttler.telemetry.frames_sent} dropped={throttler.telemetry.frames_dropped} "
                f"quantized={throttler.telemetry.adaptive_quantized_frames} "
                f"avg_enc={throttler.telemetry.avg_encode_ms:.3f}ms"
            )

        asyncio.run(_sim_stream())
