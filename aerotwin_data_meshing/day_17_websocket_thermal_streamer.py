"""Day 17: Real-Time WebSocket Thermal Field Streaming Server.

Extends the FastAPI/Starlette REST app with an asynchronous /ws/thermal
WebSocket endpoint pushing binary ATRM/ATGL or JSON thermal frames to connected
Three.js dashboard clients while supporting live seek/pause/resume commands.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Literal, Set
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import load_cad_mesh
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import normalize_for_pinn_and_threejs
from aerotwin_data_meshing.day_07_boundary_surface_tagging import tag_blade_boundary_surfaces
from aerotwin_data_meshing.day_13_thermal_field_serializer import (
    deserialize_thermal_frame_binary,
    serialize_thermal_frame_binary,
    serialize_thermal_frame_json,
)
from aerotwin_data_meshing.day_14_webgl_attribute_packer import pack_webgl_thermal_attributes
from aerotwin_data_meshing.day_16_fastapi_thermal_rest_api import (
    AeroTwinStreamState,
    create_thermal_rest_app,
)


@dataclass
class ClientSubscription:
    """Per-client WebSocket stream preferences and playback state."""

    websocket: WebSocket
    wire_format: Literal["binary_atrm", "binary_webgl", "json"] = "binary_atrm"
    quantize_u16: bool = True
    paused: bool = False
    cursor_t_s: float = 0.0


class ThermalConnectionManager:
    """Manages active WebGL dashboard WebSocket subscribers and frame broadcasts."""

    def __init__(self) -> None:
        self._clients: Dict[int, ClientSubscription] = {}

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: WebSocket) -> ClientSubscription:
        await websocket.accept()
        sub = ClientSubscription(websocket=websocket)
        self._clients[id(websocket)] = sub
        return sub

    def disconnect(self, websocket: WebSocket) -> None:
        self._clients.pop(id(websocket), None)

    def handle_control_message(self, sub: ClientSubscription, raw_text: str) -> None:
        """Apply JSON client command: pause, resume, seek(t), or format change."""
        cmd = json.loads(raw_text)
        action = cmd.get("action", "")
        if action == "pause":
            sub.paused = True
        elif action == "resume":
            sub.paused = False
        elif action == "seek":
            sub.cursor_t_s = float(np.clip(float(cmd["t"]), 0.0, 10.0))
        elif action == "format":
            fmt = cmd.get("wire_format", "binary_atrm")
            if fmt in {"binary_atrm", "binary_webgl", "json"}:
                sub.wire_format = fmt
        elif action == "quantize":
            sub.quantize_u16 = bool(cmd.get("enabled", True))

    async def send_frame_to_client(
        self, sub: ClientSubscription, state: AeroTwinStreamState, timestamp_s: float
    ) -> int:
        """Encode and transmit a single thermal frame to one WebSocket subscriber."""
        frame = state.get_frame(timestamp_s)
        if sub.wire_format == "json":
            text = serialize_thermal_frame_json(frame)
            await sub.websocket.send_text(text)
            return len(text.encode("utf-8"))
        if sub.wire_format == "binary_webgl":
            buf = pack_webgl_thermal_attributes(state.mesh, frame, 550.0, 1450.0).to_binary_buffer()
            await sub.websocket.send_bytes(buf)
            return len(buf)
        blob = serialize_thermal_frame_binary(frame, quantize_temp_u16=sub.quantize_u16)
        await sub.websocket.send_bytes(blob)
        return len(blob)

    async def broadcast_timestamp(self, state: AeroTwinStreamState, timestamp_s: float) -> int:
        """Broadcast thermal snapshot to all non-paused clients, pruning dead sockets."""
        dead: List[WebSocket] = []
        sent_bytes = 0
        for sub in list(self._clients.values()):
            if sub.paused:
                continue
            try:
                sent_bytes += await self.send_frame_to_client(sub, state, timestamp_s)
            except Exception:
                dead.append(sub.websocket)
        for ws in dead:
            self.disconnect(ws)
        return sent_bytes


def attach_websocket_routes(
    app: Any,
    state: AeroTwinStreamState,
    manager: ThermalConnectionManager,
    dt_step_s: float = 0.25,
    tick_interval_s: float = 0.05,
) -> ThermalConnectionManager:
    """Register /ws/thermal streaming route on an existing FastAPI/Starlette app."""

    async def ws_thermal_endpoint(websocket: WebSocket) -> None:
        sub = await manager.connect(websocket)
        try:
            while True:
                # Poll client control commands non-blockingly before streaming next tick
                try:
                    msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.005)
                    if msg == "close":
                        break
                    manager.handle_control_message(sub, msg)
                except asyncio.TimeoutError:
                    pass

                if not sub.paused:
                    await manager.send_frame_to_client(sub, state, sub.cursor_t_s)
                    sub.cursor_t_s += dt_step_s
                    if sub.cursor_t_s > state.frame_spec.t_max_s:
                        sub.cursor_t_s = state.frame_spec.t_min_s

                await asyncio.sleep(tick_interval_s)
        except WebSocketDisconnect:
            pass
        finally:
            manager.disconnect(websocket)

    app.router.routes.append(WebSocketRoute("/ws/thermal", ws_thermal_endpoint))
    return manager


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        state = AeroTwinStreamState(norm, tagged)
        app = create_thermal_rest_app(state)
        manager = ThermalConnectionManager()
        attach_websocket_routes(app, state, manager, dt_step_s=0.5, tick_interval_s=0.005)

        async def _verify_ws() -> None:
            scope = {
                "type": "websocket",
                "asgi": {"version": "3.0"},
                "path": "/ws/thermal",
                "raw_path": b"/ws/thermal",
                "query_string": b"",
                "headers": [],
            }
            in_q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            await in_q.put({"type": "websocket.connect"})
            await in_q.put({"type": "websocket.receive", "text": json.dumps({"action": "seek", "t": 5.0})})
            received_frames: List[bytes] = []

            async def receive() -> Dict[str, Any]:
                return await in_q.get()

            async def send(msg: Dict[str, Any]) -> None:
                if msg["type"] == "websocket.send" and "bytes" in msg:
                    received_frames.append(msg["bytes"])
                    if len(received_frames) >= 2:
                        await in_q.put({"type": "websocket.receive", "text": "close"})

            await app(scope, receive, send)
            decoded = deserialize_thermal_frame_binary(received_frames[0])
            assert len(received_frames) >= 2 and np.isclose(decoded.timestamp_s, 5.0, atol=1e-4)
            print(
                f"[Day 17] OK | ws_frames={len(received_frames)} | "
                f"seek_ts={decoded.timestamp_s:.2f}s | payload={len(received_frames[0])}B"
            )

        asyncio.run(_verify_ws())
