# Aero Twin — Member 3 (Data Ingestion & Meshing) 30-Day Engineering Roadmap

**Organization:** Infotact Solutions  
**Project:** Aero Twin (Industrial Digital Twins & SciML)  
**Role:** Member 3 — Data & Meshing (CAD Geometry, Collocation Sampling, Streaming API, Inverse Sensor Data, GPU Scaling)  
**Package:** `aerotwin_data_meshing/`

---

## Coordinate & Team Integration Contract
- **Coordinate System (Right-Handed Blade Frame):**
  - `+X`: Chordwise axis (`0.0` Leading Edge → `c` Trailing Edge)
  - `+Y`: Thickness / Pitchwise axis (Suction Side `+Y`, Pressure Side `-Y`)
  - `+Z`: Spanwise axis (`0.0` Blade Root → `H` Blade Tip)
  - `t`: Physical simulation time (`0.0s` to `10.0s`)
- **Upstream/Downstream Handoffs:**
  - **Members 1 & 2 (PINN / DeepXDE & Physics Loss):** Receive normalized `(x, y, z, t)` PyTorch `requires_grad=True` tensors, outward boundary normals, semantic boundary tags, adaptive residual samplers, and noisy inverse sensor tensors.
  - **Member 4 (React / Three.js WebGL Dashboard):** Receives deterministic vertex/index buffers (`Float32Array`/`Uint32Array`), `(x, y, z, T)` binary/JSON streaming frames over FastAPI REST + WebSockets, and 10-second playback time-series slices.

---

## Complete 30-File Dependency Map

### Week 1: CAD Geometry & Spatial Coordinate Grids (Days 1–7)
| Day | Filename | Core Responsibility | Depends On |
|---|---|---|---|
| **Day 01** | `day_01_mesh_config_and_types.py` | Physical constants, right-handed blade coordinate frame spec, bounding box/grid/metadata dataclasses, and typed pipeline exceptions. | *(Foundation)* |
| **Day 02** | `day_02_parametric_blade_cad.py` | Procedural twisted/tapered NACA-4-digit 3D turbine blade CAD generator with internal cooling channels; exports `.obj`, `.stl`, and `.glb`. | `day_01` |
| **Day 03** | `day_03_cad_loader_and_validator.py` | Multi-format CAD mesh loader (`.obj`, `.stl`, `.glb`) via `trimesh`/`meshio` + NumPy fallback; checks watertightness, manifoldness, winding, and degenerate faces. | `day_01`, `day_02` |
| **Day 04** | `day_04_mesh_repair_and_normalization.py` | Duplicate vertex welding, degenerate triangle removal, normal orientation fix, PDE coordinate normalization, and deterministic Three.js vertex/face index alignment. | `day_01`, `day_03` |
| **Day 05** | `day_05_structured_spatial_grids.py` | Structured 3D Cartesian/cylindrical `(x, y, z)` spatial grids, temporal grid `t in [0, 10s]`, and vectorized ray-casting inside-blade domain masking. | `day_01`, `day_04` |
| **Day 06** | `day_06_unstructured_tet_and_surface_mesh.py` | Unstructured volumetric tetrahedral node/cell generator, vertex-to-cell adjacency graph, Three.js buffer alignment, and `meshio`/NPZ volumetric export. | `day_01`, `day_04`, `day_05` |
| **Day 07** | `day_07_boundary_surface_tagging.py` | Geometric & normal-based extraction and tagging of boundary patches (`leading_edge`, `trailing_edge`, `root`, `tip`, `pressure_side`, `suction_side`, `cooling_channels`). | `day_01`, `day_04`, `day_06` |

### Week 2: Spatial Collocation Sampling & DeepXDE Integration (Days 8–14)
| Day | Filename | Core Responsibility | Depends On |
|---|---|---|---|
| **Day 08** | `day_08_uniform_collocation_sampler.py` | Uniform random interior volume (rejection + tet-barycentric) and boundary surface (area-weighted) collocation point sampler. | `day_01`, `day_06`, `day_07` |
| **Day 09** | `day_09_lhs_and_sobol_samplers.py` | Quasi-Monte Carlo Latin Hypercube Sampling (LHS) and scrambled Sobol sequence collocation samplers with centered $L_2$ discrepancy metrics. | `day_01`, `day_05`, `day_07`, `day_08` |
| **Day 10** | `day_10_gradient_and_curvature_features.py` | Surface curvature, cooling-channel wall distance, and leading-edge stagnation proximity features for geometric collocation weighting. | `day_04`, `day_07`, `day_09` |
| **Day 11** | `day_11_adaptive_residual_sampler.py` | Residual-based Adaptive Refinement (RAR/RAD) sampler densifying collocation points near steep thermal gradients and high PDE residual zones. | `day_08`, `day_09`, `day_10` |
| **Day 12** | `day_12_temporal_spatiotemporal_batcher.py` | Spatiotemporal `(x, y, z, t)` collocation builder with stratified temporal sampling and causal time-marching loss weights (`t = 0..10s`). | `day_01`, `day_05`, `day_09`, `day_11` |
| **Day 13** | `day_13_pytorch_autograd_tensor_adapter.py` | Converts interior/boundary/normal arrays into PyTorch `requires_grad=True` tensors formatted for Navier-Stokes + Heat PDE autograd graphs. | `day_07`, `day_11`, `day_12` |
| **Day 14** | `day_14_deepxde_geometry_bridge.py` | DeepXDE `PointCloud` / `GeometryXTime` / `PointSetBC` adapter (with pure-PyTorch fallback shim) and end-to-end Week 2 PDE batch verification. | `day_07`, `day_12`, `day_13` |

### Mid-Review: Scalar Temperature Streaming Pipeline (Days 15–18)
| Day | Filename | Core Responsibility | Depends On |
|---|---|---|---|
| **Day 15** | `day_15_thermal_field_schema.py` | Standardized `(x, y, z, T)` scalar thermal field schema, thermal stress summary stats, and Three.js `Float32Array` attribute buffer mapping. | `day_01`, `day_04`, `day_06` |
| **Day 16** | `day_16_binary_and_parquet_serializer.py` | Serializers for JSON, Apache Parquet (`pyarrow`), HDF5 (`h5py`), and compact little-endian binary WebSocket packets. | `day_04`, `day_15` |
| **Day 17** | `day_17_fastapi_thermal_rest_api.py` | FastAPI REST service delivering normalized Three.js blade geometry, boundary tags, and `(x, y, z, T)` frame slices. | `day_04`, `day_07`, `day_15`, `day_16` |
| **Day 18** | `day_18_websocket_heatmap_streamer.py` | Async WebSocket streaming server with backpressure queue, FPS throttling, and live thermal heatmap broadcast loop for WebGL. | `day_15`, `day_16`, `day_17` |

### Week 3: Inverse Sensor Data & Time-Series Slicing (Days 19–24)
| Day | Filename | Core Responsibility | Depends On |
|---|---|---|---|
| **Day 19** | `day_19_sensor_placement_and_registry.py` | Registry placing virtual thermocouples and IR pixels on tagged blade regions with exact vertex IDs and barycentric weights. | `day_01`, `day_07`, `day_15` |
| **Day 20** | `day_20_synthetic_sensor_noise_generator.py` | Synthetic transient thermal sensor dataset generator with configurable Gaussian noise, sensor drift, calibration bias, and dropout for inverse $k(T)$ discovery. | `day_12`, `day_19` |
| **Day 21** | `day_21_inverse_data_loss_loader.py` | PyTorch observation dataset pairing noisy sensor readings `(x_s, y_s, z_s, t_s, T_obs)` with inverse-variance weights for inverse PINN training. | `day_13`, `day_19`, `day_20` |
| **Day 22** | `day_22_timeseries_window_slicer.py` | 10-second (`0.0s`–`10.0s`) sliding-window and keyframe slicing engine powering Member 4's interactive playback slider. | `day_05`, `day_15`, `day_20` |
| **Day 23** | `day_23_spatiotemporal_interpolator.py` | KD-tree spatial and cubic/linear temporal interpolator projecting sparse PINN/sensor states onto arbitrary timestamps and dense Three.js vertices. | `day_06`, `day_15`, `day_22` |
| **Day 24** | `day_24_sensor_and_playback_api_ext.py` | FastAPI/WebSocket router extension serving inverse sensor datasets and 10s timeline scrub requests. | `day_17`, `day_18`, `day_21`, `day_23` |

### Week 4: Million-Point GPU Scaling & End-to-End Integration (Days 25–30)
| Day | Filename | Core Responsibility | Depends On |
|---|---|---|---|
| **Day 25** | `day_25_vectorized_million_point_sampler.py` | Vectorized chunked NumPy sampler generating 1M–5M+ blade interior & boundary collocation points without Python loops. | `day_01`, `day_08`, `day_09` |
| **Day 26** | `day_26_memmap_and_hdf5_chunk_store.py` | Out-of-core `numpy.memmap` and chunked HDF5 storage manager for multi-million-point collocation and transient thermal fields. | `day_16`, `day_25` |
| **Day 27** | `day_27_async_gpu_dataloader.py` | Asynchronous PyTorch `IterableDataset` / `DataLoader` with pinned memory and non-blocking CPU-to-GPU prefetching. | `day_13`, `day_25`, `day_26` |
| **Day 28** | `day_28_pipeline_orchestrator.py` | Automated end-to-end DAG orchestrator chaining CAD ingest, normalization, tagging, sampling, memmap caching, and streaming export. | `day_03`, `day_04`, `day_07`, `day_14`, `day_24`, `day_27` |
| **Day 29** | `day_29_data_validation_suite.py` | Automated QA suite verifying mesh topology, PDE boundary normals, QMC discrepancy, serialization round-trips, and sensor SNR bounds. | `day_04`, `day_07`, `day_09`, `day_15`, `day_20`, `day_28` |
| **Day 30** | `day_30_pinn_vs_cfd_benchmark_logger.py` | Throughput & latency benchmark logger comparing PINN collocation/streaming vs. traditional CFD mesh-IO baselines with JSON/Markdown reports. | `day_25`, `day_27`, `day_28`, `day_29` |
