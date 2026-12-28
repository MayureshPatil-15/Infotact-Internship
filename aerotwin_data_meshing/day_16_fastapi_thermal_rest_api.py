"""Day 16: FastAPI / Starlette REST Service for Blade Geometry & Thermal Frames.

Exposes standardized REST endpoints delivering normalized Three.js blade geometry,
semantic boundary patch metadata, JSON (x, y, z, T) slices, binary ATRM frames,
and packed ATGL WebGL attribute buffers to Member 4's React/Three.js frontend.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Awaitable, Callable, Dict, List, Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    CoordinateFrameSpec,
    ThermalFieldFrameSchema,
)
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import load_cad_mesh
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import (
    NormalizedBladeMesh,
    normalize_for_pinn_and_threejs,
)
from aerotwin_data_meshing.day_07_boundary_surface_tagging import (
    BoundaryTaggingResult,
    tag_blade_boundary_surfaces,
)
from aerotwin_data_meshing.day_13_thermal_field_serializer import (
    build_thermal_frame_from_mesh,
    serialize_thermal_frame_binary,
    serialize_thermal_frame_json,
)
from aerotwin_data_meshing.day_14_webgl_attribute_packer import pack_webgl_thermal_attributes

try:
    from fastapi import FastAPI, Query, Response  # type: ignore
    from fastapi.middleware.cors import CORSMiddleware  # type: ignore

    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware as StarletteCORS
from starlette.requests import Request
from starlette.responses import JSONResponse, Response as StarletteResponse
from starlette.routing import Route


class AeroTwinStreamState:
    """In-memory digital twin mesh, boundary tags, and frame synthesis state."""

    def __init__(
        self,
        mesh: NormalizedBladeMesh,
        tagging: BoundaryTaggingResult,
        frame_spec: CoordinateFrameSpec | None = None,
    ) -> None:
        self.mesh = mesh
        self.tagging = tagging
        self.frame_spec = frame_spec or CoordinateFrameSpec()
        self.frame_counter = 0
        self.current_timestamp_s = self.frame_spec.t_min_s

    def get_frame(self, timestamp_s: float | None = None) -> ThermalFieldFrameSchema:
        """Synthesize or retrieve (x, y, z, T) frame clamped within [t_min, t_max]."""
        t_val = self.current_timestamp_s if timestamp_s is None else float(timestamp_s)
        t_clamped = float(np.clip(t_val, self.frame_spec.t_min_s, self.frame_spec.t_max_s))
        self.frame_counter += 1
        self.current_timestamp_s = t_clamped
        return build_thermal_frame_from_mesh(
            self.mesh.vertices,
            frame_id=self.frame_counter,
            timestamp_s=t_clamped,
            mesh_id=self.mesh.metadata.mesh_id,
        )


def _geometry_payload(state: AeroTwinStreamState) -> Dict[str, Any]:
    return {
        "metadata": state.mesh.metadata.to_dict(),
        "vertex_count": int(state.mesh.vertices.shape[0]),
        "face_count": int(state.mesh.faces.shape[0]),
        "positions": np.round(state.mesh.threejs_positions, 6).tolist(),
        "normals": np.round(state.mesh.vertex_normals.astype(np.float32).ravel(), 6).tolist(),
        "indices": state.mesh.threejs_indices.tolist(),
    }


def _boundaries_payload(state: AeroTwinStreamState) -> Dict[str, Any]:
    return {
        zone: {
            "spec": asdict(patch.spec),
            "vertex_indices": patch.vertex_indices.tolist(),
        }
        for zone, patch in state.tagging.patches.items()
    }


def create_thermal_rest_app(state: AeroTwinStreamState) -> Any:
    """Create FastAPI (or Starlette fallback) ASGI app with Aero Twin REST routes."""
    if _HAS_FASTAPI:
        app = FastAPI(title="Aero Twin Member 3 Thermal Streaming API", version="0.1.0")
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @app.get("/health")
        async def health() -> Dict[str, Any]:
            return {"status": "ok", "backend": "fastapi", "mesh_id": state.mesh.metadata.mesh_id}

        @app.get("/mesh/geometry")
        async def mesh_geometry() -> Dict[str, Any]:
            return _geometry_payload(state)

        @app.get("/mesh/boundaries")
        async def mesh_boundaries() -> Dict[str, Any]:
            return _boundaries_payload(state)

        @app.get("/thermal/frame")
        async def thermal_frame_json(t: float = Query(0.0, ge=0.0, le=10.0)) -> Response:
            frame = state.get_frame(t)
            return Response(content=serialize_thermal_frame_json(frame), media_type="application/json")

        @app.get("/thermal/frame/binary")
        async def thermal_frame_binary(
            t: float = Query(0.0, ge=0.0, le=10.0),
            quantize: bool = Query(False),
        ) -> Response:
            frame = state.get_frame(t)
            blob = serialize_thermal_frame_binary(frame, quantize_temp_u16=quantize)
            return Response(content=blob, media_type="application/octet-stream")

        @app.get("/thermal/webgl")
        async def thermal_webgl(t: float = Query(0.0, ge=0.0, le=10.0)) -> Response:
            frame = state.get_frame(t)
            pkt = pack_webgl_thermal_attributes(state.mesh, frame, 550.0, 1450.0)
            return Response(content=pkt.to_binary_buffer(), media_type="application/octet-stream")

        return app

    async def health_s(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "backend": "starlette", "mesh_id": state.mesh.metadata.mesh_id})

    async def mesh_geometry_s(request: Request) -> JSONResponse:
        return JSONResponse(_geometry_payload(state))

    async def mesh_boundaries_s(request: Request) -> JSONResponse:
        return JSONResponse(_boundaries_payload(state))

    async def thermal_frame_s(request: Request) -> StarletteResponse:
        t = float(request.query_params.get("t", "0.0"))
        frame = state.get_frame(t)
        return StarletteResponse(serialize_thermal_frame_json(frame), media_type="application/json")

    async def thermal_frame_bin_s(request: Request) -> StarletteResponse:
        t = float(request.query_params.get("t", "0.0"))
        quant = request.query_params.get("quantize", "false").lower() == "true"
        blob = serialize_thermal_frame_binary(state.get_frame(t), quantize_temp_u16=quant)
        return StarletteResponse(blob, media_type="application/octet-stream")

    async def thermal_webgl_s(request: Request) -> StarletteResponse:
        t = float(request.query_params.get("t", "0.0"))
        pkt = pack_webgl_thermal_attributes(state.mesh, state.get_frame(t), 550.0, 1450.0)
        return StarletteResponse(pkt.to_binary_buffer(), media_type="application/octet-stream")

    app_s = Starlette(
        routes=[
            Route("/health", health_s),
            Route("/mesh/geometry", mesh_geometry_s),
            Route("/mesh/boundaries", mesh_boundaries_s),
            Route("/thermal/frame", thermal_frame_s),
            Route("/thermal/frame/binary", thermal_frame_bin_s),
            Route("/thermal/webgl", thermal_webgl_s),
        ]
    )
    app_s.add_middleware(StarletteCORS, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    return app_s


async def invoke_asgi_http(app: Any, path: str, query_string: str = "") -> Tuple[int, bytes]:
    """Minimal in-process ASGI HTTP GET helper for dependency-free endpoint tests."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": [(b"host", b"localhost")],
    }
    status_code = 500
    chunks: List[bytes] = []

    async def receive() -> Dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, b"".join(chunks)


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        state = AeroTwinStreamState(norm, tagged)
        app = create_thermal_rest_app(state)

        async def _verify() -> None:
            s1, b1 = await invoke_asgi_http(app, "/health")
            s2, b2 = await invoke_asgi_http(app, "/mesh/boundaries")
            s3, b3 = await invoke_asgi_http(app, "/thermal/frame/binary", "t=4.0&quantize=true")
            s4, b4 = await invoke_asgi_http(app, "/thermal/webgl", "t=4.0")
            assert s1 == 200 and json.loads(b1)["status"] == "ok"
            assert s2 == 200 and "leading_edge" in json.loads(b2)
            assert s3 == 200 and b3[:4] == b"ATRM"
            assert s4 == 200 and b4[:4] == b"ATGL"
            print(
                f"[Day 16] OK | backend={json.loads(b1)['backend']} | "
                f"ATRM={len(b3)}B | ATGL={len(b4)}B"
            )

        asyncio.run(_verify())
