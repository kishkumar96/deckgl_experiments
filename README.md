# Pacific Marine Forecast Visualization — GPU Particle Experiments

Browser-based animated particle visualizations for wind, wave, and ocean current forecast data across Pacific Island countries. Built as a local prototype workspace using static HTML, WebGL2, MapLibre GL, and Zarr. No build pipeline — serve the files over HTTP and open in a browser.

The source data is produced by the [SWAN](https://swanmodel.sourceforge.io/) wave model on an unstructured mesh, as part of the [CIS-Pac5 programme](https://gem.spc.int/) led by SPC's Geoscience, Energy and Maritime Division.

---

## Demo pages

| File | Region | Field | Data source |
|------|--------|-------|-------------|
| `index.html` | Niue | Wind + wave energy | Per-step JSON (`niue_flow_tN.json`) |
| `index_zarr.html` | Niue | Wind + wave energy | `niue_forecast.zarr` |
| `index_swan.html` | Rarotonga | Wind + wave energy | `niue_forecast.zarr` |
| `index_wave_energy.html` | Cook Islands | Wave energy transport | `widget5/SWAN_UGRID.zarr` |
| `index_ocean3d.html` | Niue | Ocean currents (3D depth) | `niue_ocean3d.zarr` |
| `deckgl.html` | Niue | Wind + wave energy | Per-step JSON (`niue_flow_tN.json`) |
| `windjs.html` | Niue | Wind + wave energy | Per-step JSON (CPU reference build) |

`debug.html` and `debug_swan.html` are diagnostic pages for validating asset loading and MapLibre setup — they do not render particles.

---

## Particle system architecture

### The core GPU engine (used by all pages except `windjs.html`)

Six of the seven rendering pages use the same **WebGL2 GPU particle system** with no external particle library. The key idea is that particle state is stored entirely in GPU textures, so all 65,536 particles are advanced and drawn in parallel on the GPU every frame.

**Particle state texture**
Each particle is one texel in a `PARTICLE_RES × PARTICLE_RES` RGBA texture (default 256×256 = 65,536 particles). Each texel stores `(x, y, age, speed)` as normalised floats:
- `x, y` — particle position in normalised domain coordinates `[0, 1]²`
- `age` — normalised lifetime `[0, 1]`, incremented each frame
- `speed` — current velocity magnitude in m/s, used for colour mapping

On devices without `EXT_color_buffer_float`, the system falls back to RGBA8 (quantized) particle textures automatically.

**Four render passes per frame**

1. **Update pass** (`SRC_FRAG_UPDATE`) — fragment shader renders into a new particle FBO. For each texel it reads the current position, samples the blended velocity field using 4th-order Runge-Kutta advection, advances position, increments age, and respawns dead particles (out of bounds, age ≥ 1, random dropout at `DROP_RATE = 0.003`).

2. **Draw pass** (`SRC_VERT_DRAW` / `SRC_FRAG_DRAW`) — instanced draw: one `gl.drawArraysInstanced` call renders all `PARTICLE_RES²` particles. Each instance draws 9 vertices: 6 for a screen-aligned rectangle (the trail body) and 3 for an arrowhead at the leading tip. Positions come from sampling the previous and current particle textures by `gl_InstanceID`. The draw vertex shader projects normalised domain coordinates to canvas pixels via a Web Mercator formula matching MapLibre's internal projection.

3. **Composite pass** (`SRC_FRAG_COMPOSITE`) — ping-pong trail fade. Reads the previous trail FBO, multiplies alpha by `FADE_AMOUNT` (0.97–0.982 depending on page), then composites the new line segments on top. Written to the other trail FBO.

4. **Display pass** (`SRC_FRAG_DISPLAY`) — final blit to screen with optional bloom (bright streaks glow) and vignette (edge darkening). The bloom samples the trail at 9 nearby offsets, extracts pixels above a threshold, and adds a weighted sum back. Used in `index_ocean3d.html`; the other pages blit directly.

**Velocity field textures**
Scatter-point data on the unstructured mesh cannot be sampled directly. Before particles run, the raw `(lon, lat, u, v)` scatter data is baked into a regular `256×256` RG float texture using **Inverse Distance Weighting (IDW)** on the CPU:

```
for each grid cell:
    find K=5 nearest mesh nodes using a spatial bin grid (80×80 buckets)
    weight each node by 1/distance
    store weighted average (u, v)
```

Two timestep textures are kept alive at all times (`u_wind_a`, `u_wind_b`). The update shader blends between them using a `texAlpha` counter that advances `1/FRAMES_PER_STEP` per frame (default 120 frames = ~2 seconds per timestep). When `texAlpha` reaches 1.0 the buffers flip, the next timestep is promoted, and a prefetch fetches the one after that.

**Colour ramp**
All pages share the same 7-stop speed-to-colour ramp: deep blue (still) → cyan → teal → pale yellow → orange → red (extreme). Wind is mapped 0–42 m/s; ocean currents use a tighter 0–2 m/s range.

---

### How each page differs

**`index.html`** — the baseline. Raw WebGL2, data from per-step JSON files. IDW baked from `niue_mesh.json` + `niue_flow_tN.json`. Linear temporal blending between timesteps.

**`index_zarr.html` / `index_swan.html`** — identical GPU render logic to `index.html`. The only difference is data loading: instead of fetching 205 individual JSON files, timestep slices are read on demand from a Zarr chunked array store using `zarr.js`. This eliminates the large per-step JSON files and allows lazy loading.

**`index_wave_energy.html`** — same GPU engine, tuned for wave energy transport vectors (`transp_x`, `transp_y` from SWAN output). Reads from `SWAN_UGRID.zarr`. Higher `DROP_RATE = 0.0032` for more particle turnover, as wave energy fields have stronger spatial gradients than wind.

**`index_ocean3d.html`** — the most advanced page. Three key upgrades over the baseline:

- **Depth dimension**: data is a 4D Zarr array `[time, depth, lat, lon]`. A vertical slider loads a completely new set of velocity textures for the selected depth level and respawns all particles.
- **Catmull-Rom cubic temporal interpolation**: the update shader receives four timestep textures (`t-1`, `t+0`, `t+1`, `t+2`) and interpolates with a cubic spline instead of linear blend, producing smoother velocity transitions between timesteps.
- **Ocean-aware spawning**: dead particles try up to 8 candidate positions, testing each against the velocity field (`|v| > 0.003 m/s`). This keeps particles in the water rather than scattering onto land cells.
- **Bloom + vignette display pass**: post-processing on the final blit.

**`deckgl.html`** — same custom GLSL shaders wrapped inside a proper `deck.gl` layer subclass (`WindParticleLayer extends deck.Layer`). All GPU state (FBOs, shader programs, particle textures) lives in `this.state`, managed through deck.gl's `initializeState` / `updateState` / `draw` / `finalizeState` lifecycle. The `Deck` instance runs with `_animate: true` for continuous rendering. View state is synced bidirectionally with a MapLibre map. Functionally identical to `index.html` — this was an experiment to see whether the custom shader approach fits cleanly into deck.gl's abstraction.

**`windjs.html`** — a **CPU Canvas 2D reference build**, not the primary approach. A custom `WindJS` class maintains 4,000 particle objects on the CPU. Each frame it samples an IDW-baked `256×256 Float32Array` via bilinear interpolation, advances positions in normalised UV space, and draws line segments using the Canvas 2D API. Trail fade is done by drawing the offscreen trail canvas back onto itself with `globalAlpha = FADE_AMOUNT` using the `copy` composite operation. Built for comparison and debugging — the GPU pages run at far higher particle counts and frame rates.

---

## Source data

The forecast data is produced by **SWAN (Simulating WAves Nearshore) version 41.51** run on an unstructured UGRID mesh by the **SPC Ocean Team (GEM division)** under the **CIS-Pac5 programme** (funded by the Green Climate Fund, led by UNEP).

| Property | Value |
|----------|-------|
| Source format | NetCDF4 / CF-1.12 / UGRID-1.0 |
| Forecast horizon | 205 hourly timesteps (7 days) |
| Mesh nodes | 7,433 |
| Spatial extent (Niue) | 170.50°W – 169.00°W, 19.50°S – 18.50°S |
| Depth range | 1 m – 5,301 m |
| Wind forcing | NOAA GFS global forecast |

Key variables used by the visualizations:

| Variable | Description |
|----------|-------------|
| `u10`, `v10` | 10 m eastward / northward wind (m/s) |
| `transp_x`, `transp_y` | Wave energy transport components (W/m) |
| `hs` | Significant wave height (m) |
| `u`, `v` (ocean3d) | Ocean current velocity components (m/s) at depth |

---

## Running locally

All demos use `fetch()` for data loading and must be served over HTTP:

```bash
python3 -m http.server 8000
```

Then open any of:

```
http://localhost:8000/index.html
http://localhost:8000/index_zarr.html
http://localhost:8000/index_swan.html
http://localhost:8000/index_wave_energy.html
http://localhost:8000/index_ocean3d.html
http://localhost:8000/deckgl.html
http://localhost:8000/windjs.html
```

WebGL2 is required for all GPU pages. Tested in Chrome, Edge, and Firefox 63+.

---

## Regenerating exported data

### JSON timestep export (used by `index.html`, `deckgl.html`, `windjs.html`)

`export_flow.py` reads the source NetCDF and writes `niue_mesh.json` plus one `niue_flow_tN.json` per timestep.

```bash
pip install numpy xarray
```

Edit the input path in `export_flow.py`:
```python
NC_PATH = r"/path/to/ForecastNiue_latest.nc"
```

```bash
python3 export_flow.py
```

### Zarr export (used by `index_zarr.html`, `index_swan.html`)

`export_zarr.py` converts the same NetCDF source into `niue_forecast.zarr/` with one chunk per timestep per variable.

```bash
pip install zarr xarray netcdf4 numpy
python3 export_zarr.py
```

### SWAN unstructured Zarr export (used by `index_wave_energy.html`)

`export_swan.py` converts SWAN UGRID output into `swan_forecast.zarr/`.

```bash
python3 export_swan.py
```

### Ocean 3D export (used by `index_ocean3d.html`)

`export_ocean3d.py` converts the 3D ocean current NetCDF (time × depth × lat × lon) into `niue_ocean3d.zarr/`.

```bash
python3 export_ocean3d.py
```

---

## Dependencies

All browser dependencies are vendored in `lib/` for offline use:

| Library | Version | Used by |
|---------|---------|---------|
| MapLibre GL JS | 3.6.2 | All pages |
| zarr.js (UMD) | 0.5.x | `index_zarr.html`, `index_swan.html`, `index_wave_energy.html`, `index_ocean3d.html` |
| deck.gl (CDN) | 9.x | `deckgl.html` only |

`package.json` lists `@deck.gl/react` but it is only used by `deckgl.html` (loaded from CDN). No npm install is needed to run any page.

---

## Project notes

- No build pipeline. Each HTML file is self-contained.
- Large binary assets (`.zarr` stores, per-step JSON files) are committed directly for local convenience.
- Some pages load MapLibre from CDN with a local fallback; others use `lib/` only.
- `windjs.html` is a CPU Canvas 2D reference implementation kept for comparison. For production use, prefer the WebGL2 GPU pages.
