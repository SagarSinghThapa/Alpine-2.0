# Alpine Explorer 2.0: AI-Powered Multispectral Geospatial Intelligence & Mountain Travel Suitability Platform

## What This Is

Alpine Explorer 2.0 is an academic research-grade and production-oriented geospatial intelligence platform for high-altitude mountain environments. It integrates multi-spectral PlanetScope satellite imagery (4-band and 8-band SuperDove), elevation-aware terrain classification, Usable Data Mask (UDM2) quality filtering, multi-criteria Analytic Hierarchy Process (AHP) decision models, an offline-first GPS breadcrumb tracker, and a grounded agentic AI safety assistant.

## Core Value

Deliver scientifically verified, georeferenced mountain terrain intelligence and explainable travel suitability assessments that strictly eliminate false snow/cloud hallucinations without over-claiming automated safety guarantees.

## Business & Academic Context

- **Target Audience**: Mountain travelers, high-altitude expedition planners, geospatial researchers, and disaster response teams.
- **Success Metric**: High snow/ice recall ($\ge 85\%$) balanced with non-trivial precision ($\ge 50\%$) and verified zero-leakage test performance, serving real-time tiles and explainable suitability scores.
- **Academic Mandate**: Elevation of a B.Tech minor project into a research-grade Major Project with rigorous ablation benchmarks, calibration curves, and publication-ready documentation.

## Requirements

### Validated (Historical Minor Project / v1.1 Baseline)
- Preprocessing band-order and loss contracts (B6/B4/B2 for 8-band, B3/B2/B1 for 4-band, raw logits to loss).
- Direction A model collapse resolved (removed UDM2 from direct neural inputs).
- 156-sample locked test baseline established in Phase 6.4 (34.62% accuracy, 90.00% snow recall, 10.59% snow precision).
- Streamlit interactive prototype operational for initial visual demonstration.

### Active (Major Project Scope)
- [ ] **REG-01**: Multi-scene satellite acquisition registry tracking 17 historical composites and 9 new SuperDove strips.
- [ ] **LOAD-01**: Windowed out-of-core GeoTIFF patch generator supporting both 4-band and 8-band imagery.
- [ ] **UDM2-01**: UDM2 quality filter pipeline separating genuine atmospheric obstruction from surface snow.
- [ ] **GT-01**: Gold-standard ground truth dataset reconciling 229 legacy records and 100 frozen Phase 7 records (`human_review_v2_frozen.csv`).
- [ ] **SPLIT-01**: Spatial buffering ($\ge 2\text{ km}$ buffer) and temporal holdout splitting with mathematical zero-leakage guarantee.
- [ ] **ARCH-01**: Modular Swin-Tiny Transformer architecture with pluggable 3-channel, 4-channel, and 8-channel spectral adapters.
- [ ] **TRAIN-01**: Reproducible mixed-precision GPU training tailored to 4GB VRAM (NVIDIA GeForce RTX 3050 Laptop).
- [ ] **EVAL-01**: Independent scientific evaluation with temperature scaling, uncertainty estimation, and reliability diagrams.
- [ ] **GEO-01**: Geospatial tiling pipeline producing georeferenced prediction rasters and Web Mercator Slippy tiles.
- [ ] **AHP-01**: Multi-criteria AHP engine synthesizing terrain, live weather, road condition, and 10-year historical climate baselines.
- [ ] **APP-01**: High-performance FastAPI REST backend paired with a modern Next.js/React/Tailwind/MapLibre dashboard.
- [ ] **NAV-01**: Offline client-side GPS breadcrumb recording, return-route recovery, and GPX export with documented browser background constraints.
- [ ] **AI-01**: Grounded agentic AI travel assistant with strict tool sandboxing and zero hallucinated safety overrides.
- [ ] **DOC-01**: Comprehensive major project report, reproducibility package, and containerized deployment setup.

### Out of Scope
- **Real-Time Satellite Tasking**: The system processes pre-acquired PlanetScope archives, not live on-demand constellation tasking.
- **Autonomous Emergency Dispatch / Guaranteed Travel Safety**: The platform is an advisory intelligence aid; automated safety guarantees are explicitly prohibited.
- **Direct Neural Ingestion of UDM2 Masks**: UDM2 is restricted to quality auditing and dataset filtering to prevent test-time domain collapse.
- **Unbounded Web Scraping**: The agentic assistant operates exclusively on verified API tool endpoints.

## Brownfield Context & Preservation Rules

This repository builds upon an existing codebase. The following strict preservation rules are active:
1. **Preserve Checkpoints**: Do not delete or overwrite Phase 6.4 checkpoints (`alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` and `alpine_explorer/checkpoints/`).
2. **Preserve Human Reviews**: Maintain `alpine_explorer/scratch/phase7/human_review_v2_frozen.csv` (SHA256: `F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF`) and legacy 229-record review datasets.
3. **Preserve Datasets**: Retain all 17 original GeoTIFF composites and 9 new PlanetScope strips without committing large binary rasters to Git.
4. **Preserve Historical Documentation**: Historical GSD records in `.gsd/` are reconciled and retained as baseline references.

## Technical Environment

- **OS / Platform**: Windows 11 (PowerShell environment)
- **Compute**: NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB dedicated VRAM), 16 GB System RAM
- **Python Runtime**: Python 3.11+ in root virtual environment (`.venv`)
- **Key Libraries**: PyTorch, torchvision, Hugging Face Transformers, Rasterio, GDAL, NumPy, Pandas, Scipy, FastAPI, Pydantic, Streamlit, Folium
- **Frontend Stack**: Next.js 14+, React, TypeScript, Tailwind CSS, MapLibre GL JS
