# Niue Marine Forecast Visualization Experiments

This repository contains a set of browser-based visualization experiments for exploring marine forecast data around Niue. The project focuses on animated particles, wave and wind fields, and 3D-style ocean current rendering using static HTML, WebGL, MapLibre, and locally exported forecast assets.

The repo is primarily a local prototype workspace rather than a packaged application. Most demos are designed to be served as static files over HTTP.

## What is in the repo

- `index_ocean3d.html`  
  Main 3D ocean-current style viewer for the `niue_ocean3d.zarr/` dataset, with time playback, depth controls, and GPU particle advection.

- `index_zarr.html`  
  Zarr-backed Niue wind and wave visualization that reads forecast chunks directly in the browser.

- `deckgl.html`  
  A deck.gl-based particle rendering experiment using `niue_mesh.json` and the `niue_flow_t*.json` timestep exports.

- `windjs.html`  
  Canvas-based wind and wave animation using the same JSON timestep assets.

- `index_wave_energy.html`  
  Wave-energy transport visualization variant.

- `debug.html`, `debug_swan.html`  
  Small debugging pages for validating asset loading and rendering setup.

- `export_flow.py`  
  Converts the source NetCDF forecast into:
  - `niue_mesh.json`
  - `niue_flow_t*.json`

- `export_zarr.py`  
  Converts the source NetCDF forecast into a browser-friendly Zarr store:
  - `niue_forecast.zarr/`

- `niue_forecast.zarr/`, `niue_ocean3d.zarr/`, `swan_forecast.zarr/`  
  Pre-exported forecast datasets used directly by the HTML demos.

- `lib/`  
  Local browser dependencies:
  - MapLibre GL JS
  - `zarr.umd.js`

## Data

The visualizations are built around forecast products for Niue on an unstructured mesh. Based on the exporter scripts and dataset metadata in this repo:

- Source format: NetCDF / UGRID
- Forecast horizon: 205 hourly timesteps
- Mesh size: 7,433 nodes
- Key variables used:
  - `u10`, `v10` for wind vectors
  - `transp_x`, `transp_y` for wave-energy transport
  - `hs` for significant wave height

Some pages also use separate Zarr stores and preprocessed current fields for ocean-current rendering.

## Running locally

Because the demos fetch JSON and Zarr assets with `fetch()`, open the repo through a local HTTP server instead of opening files directly in the browser.

### Option 1: Python HTTP server

```bash
python3 -m http.server 8000
```

Then open one of these pages:

- `http://localhost:8000/index_ocean3d.html`
- `http://localhost:8000/index_zarr.html`
- `http://localhost:8000/deckgl.html`
- `http://localhost:8000/windjs.html`

## Regenerating data exports

### JSON timestep export

`export_flow.py` reads a NetCDF forecast file and writes:

- `niue_mesh.json`
- `niue_flow_t0.json` ... `niue_flow_t204.json`

Expected Python packages:

```bash
pip install numpy xarray
```

The input path is currently hardcoded in the script:

```python
NC_PATH = r"/mnt/c/Users/kishank/Downloads/ForecastNiue_latest.nc"
```

Update that path before running:

```bash
python3 export_flow.py
```

### Zarr export

`export_zarr.py` converts the same NetCDF source into `niue_forecast.zarr/`, using one chunk per timestep per variable for efficient browser reads.

Expected Python packages:

```bash
pip install zarr xarray netcdf4 numpy
```

Run:

```bash
python3 export_zarr.py
```

## Project notes

- This repo is experiment-oriented and currently has no build pipeline or formal app structure.
- Some demos use local browser libraries in `lib/`, while others load dependencies from CDNs.
- Large binary and generated assets are committed directly in the repository for convenience during local testing.
- `package.json` is minimal and does not currently define an application workflow or scripts.

## Suggested next improvements

- Add screenshots or GIFs for each visualization entry point.
- Move hardcoded dataset paths into configuration or environment variables.
- Add a small static server script or npm task for easier startup.
- Document the data schema for each exported format.
- Separate prototype pages from the main recommended demo.
