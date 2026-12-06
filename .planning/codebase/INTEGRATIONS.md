---
last_mapped_commit: b523a718ca05a0e5f10e5cb17dd6dc2550854e9e
last_mapped_at: 2026-11-18
---
<!-- refreshed: 2026-11-18 -->

# External Integrations

**Analysis Date:** 2026-11-18

## APIs & External Services

**Pretrained ML Model Hub:**
- Hugging Face Hub (`microsoft/swin-tiny-patch4-window7-224`) - Downloads pretrained Swin-Tiny Vision Transformer weights and `AutoImageProcessor` configuration on first run, then reuses local disk cache
  - SDK/Client: `transformers` (`SwinModel.from_pretrained`, `AutoImageProcessor.from_pretrained`, `SwinForImageClassification.from_pretrained`) in `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/train.py`, `alpine_explorer/phase6_train.py`, `alpine_explorer/colab_swin_test.py`, `alpine_explorer/smoke_test.py`, and `alpine_explorer/scratch/phase6_4/*.py`
  - Auth: None required (public repository); offline cache-only operation supported via `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`

**Map Tile Services (Browser Client-Side):**
- Google Satellite Hybrid Tiles (`https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}`) - Default satellite imagery base layer rendered inside Leaflet maps (`alpine_explorer/core/map_renderer.py`, lines 109–116 and 184–189)
  - SDK/Client: `folium.TileLayer` rendered via `streamlit_folium.st_folium` (`alpine_explorer/app.py`)
  - Auth: None (unauthenticated public tile URL; subject to Google Maps tile usage policies if deployed publicly)
- OpenTopoMap (`OpenTopoMap`) - Secondary toggleable topographic tile layer (`alpine_explorer/core/map_renderer.py`, lines 119 and 190)
  - SDK/Client: `folium.TileLayer('OpenTopoMap', ...)`
  - Auth: None

**Web Fonts CDN (Browser Client-Side):**
- Google Fonts (`https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=Orbitron:wght@400;700;900&display=swap`) - Loads `Inter` and `Orbitron` typography via CSS `@import` in `alpine_explorer/app.py` (line 39) and generated HTML failure reports in `alpine_explorer/failure_analysis.py` (line 384)
  - SDK/Client: Browser CSS `@import`
  - Auth: None

**Satellite Imagery Provider (Offline / Manual Ingestion):**
- Planet Labs (PlanetScope 8-band SuperDove & UDM2 masks) - Upstream source of 16-bit multispectral GeoTIFF composites (`*_composite.tif`) and Usable Data Mask 2 files (`*_udm2.tif`)
  - SDK/Client: None — no live Planet API integration exists in code; scenes are downloaded manually out-of-band and placed under `alpine_explorer/satellite_data/` (`alpine_explorer/core/tif_loader.py`, `alpine_explorer/failure_analysis.py`)
  - Auth: Not applicable in runtime code

**Optional Cloud Training Environment:**
- Google Colab & Google Drive - Referenced only by the standalone notebook-style script `alpine_explorer/colab_swin_test.py` using `/content/drive/MyDrive/` paths for T4 GPU experimentation

## Data Storage

**Databases:**
- None (no SQL, NoSQL, or vector database)
- Station coordinates, elevations, snow susceptibilities, and 10-year monthly terrain baselines are stored as static Python dicts (`HILL_STATIONS`) in `alpine_explorer/config.py`

**File Storage:**
- Local filesystem only (all paths relative to `alpine_explorer/`):
  - Multispectral satellite GeoTIFFs & UDM2 masks: `alpine_explorer/satellite_data/{city}/{year}/{MM}_{mmm}/{city}_{mmm}{yy}_composite.tif` and `*_udm2.tif` (directories populated for `darjeeling`, `manali`, `munsyari`, `ooty`; `shimla` is configured in `alpine_explorer/config.py` without local tiles)
  - Optional Digital Elevation Model (DEM) tiles: `alpine_explorer/satellite_data/{city}_dem.tif` (falls back to flat scalar plane from `HILL_STATIONS[city]["elevation"]` in `alpine_explorer/core/tif_loader.py`, lines 68–105)
  - Model checkpoints (PyTorch `.pt`): `alpine_explorer/checkpoints/best_model.pt` (loaded by `TerrainClassifier` in `alpine_explorer/core/terrain_classifier.py`, line 401), plus `last_model.pt`, `final_model.pt`, `emergency_last_model.pt`, and Phase 6.4 experiment checkpoints in `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` and `checkpoints_c/best_model.pt`
  - Dataset manifests & logs (CSV): `alpine_explorer/training_log.csv`, `alpine_explorer/scratch/train_tasks_v2.csv`, `alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv`, `alpine_explorer/scratch/phase6_4/reports/training_log_*.csv`
  - Evaluation & diagnostic artifacts (JSON/HTML): `alpine_explorer/outputs/evaluation_report.json` (read by Streamlit Debug Mode in `alpine_explorer/app.py`, line 206), `alpine_explorer/failure_results.json`, `alpine_explorer/failure_report.html`, `alpine_explorer/scratch/phase6_4/reports/*.json`
  - Static assets: `alpine_explorer/assets/logo.jpg`

**Caching:**
- In-process singleton model cache: `TerrainClassifier._cached_model` and `TerrainClassifier._cached_processor` prevent reloading weights across Streamlit reruns (`alpine_explorer/core/terrain_classifier.py`, lines 388–417)
- Streamlit session cache: `st.session_state.results` caches per-run analysis outputs (`alpine_explorer/app.py`, lines 185–188, 310–326)
- Hugging Face local disk cache: OS default Hugging Face cache directory (`~/.cache/huggingface/`), enforced offline in Phase 6.4 scripts via `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`
- GDAL raster cache: Bounded to 64 MB via `GDAL_CACHEMAX=64` in `alpine_explorer/scratch/phase6_4/*.py`; open `rasterio` handles cached per dataset instance in `CachingTerrainDataset.file_handles` (`alpine_explorer/scratch/phase6_4/train_exp_b.py`, lines 76–81)
- No external cache server (no Redis or Memcached)

## Authentication & Identity

**Auth Provider:**
- None (no authentication, user accounts, RBAC, or session tokens)
- Implementation: Open localhost Streamlit UI; `.gsd/SPEC.md` explicitly requires out-of-the-box execution without API keys

## Monitoring & Observability

**Error Tracking:**
- None (no Sentry, Datadog, Bugsnag, or OpenTelemetry SDK)

**Logs:**
- Structured in-memory pipeline tracer: `PipelineLogger` (`alpine_explorer/core/pipeline_logger.py`) records timestamped `LogEntry(stage, event, detail, timestamp, icon)` items across `INGESTION`, `VISION`, `AHP`, `VALIDATION`, and `MAP` stages and displays them in the "🔍 Pipeline Trace" tab of `alpine_explorer/app.py` (lines 523–530)
- Training & batch diagnostics: stdout `print()` logs and persistent CSV logs (`alpine_explorer/training_log.csv`, `alpine_explorer/scratch/phase6_4/reports/training_log_*.csv`)
- Third-party log suppression: `transformers.logging.set_verbosity_error()` in `alpine_explorer/core/terrain_classifier.py` (line 29)

## CI/CD & Deployment

**Hosting:**
- Localhost only (`cd alpine_explorer && streamlit run app.py`) — no cloud hosting provider, PaaS manifest, or container orchestration detected

**CI Pipeline:**
- None (no `.github/workflows/`, `.gitlab-ci.yml`, or automated CI runner)
- Manual local metadata checks exist in `scripts/validate-all.ps1` and `scripts/validate-all.sh` (validates GSD skills, workflows, and templates only; does not run Python tests)

## Environment Configuration

**Required env vars:**
- None required for standard execution
- Optional runtime variables set in Phase 6.4 training/evaluation scripts (`alpine_explorer/scratch/phase6_4/*.py`):
  - `GDAL_CACHEMAX` (`64`) - Bounds GDAL block cache memory during rasterio window reads
  - `HF_HUB_OFFLINE` (`1`) - Disables Hugging Face Hub network requests
  - `TRANSFORMERS_OFFLINE` (`1`) - Disables Transformers model/processor network requests

**Secrets location:**
- Not applicable — no `.env` files, `.streamlit/secrets.toml`, or API credentials are present or consumed by the codebase

## Webhooks & Callbacks

**Incoming:**
- None

**Outgoing:**
- None

---

*Integration audit: 2026-11-18*
