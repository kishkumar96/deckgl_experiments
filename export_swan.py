"""export_swan.py

Convert SWAN_UGRID.nc → a Zarr v2 store (swan_forecast.zarr/).
Used by index_swan.html for GPU-accelerated wind & wave visualization.

The SWAN_UGRID.nc file contains wave forecast data for Rarotonga (Cook Island):
  • 181 timesteps (hourly, 7+ days)
  • 14,968 mesh nodes
  • 28,491 triangular faces
  • Variables: hs (wave height), u10/v10 (wind), dirm/dirp (wave direction), tm02/tpeak (period)

Advantages over per-timestep JSON:
  • 1 HTTP directory tree instead of ~181 separate .json files
  • float32 binary chunks — ~5× smaller than JSON float text
  • Browser fetches only the chunks it needs (1 chunk = 1 timestep)
  • Zarr stores NaN natively — no manual fill-value handling in JS

Chunk layout: (1, n_nodes) means every HTTP request returns exactly one
timestep's worth of data for one variable.

Compression: intentionally off — zarr.umd.js 0.5.x has no Blosc/zstd codec
built in, so uncompressed chunks are safest for browser delivery.

Run:
    pip install zarr xarray netcdf4 numpy
    python3 export_swan.py
"""

import os
import shutil
import numpy as np
import xarray as xr
import zarr

NC_PATH = r"/home/kishank/deckgl experiment/SWAN_UGRID.nc"
OUT_DIR = "swan_forecast.zarr"

# Primary variables
VECTOR_U = "u10"          # Wind eastward component (m/s)
VECTOR_V = "v10"          # Wind northward component (m/s)
SCALAR   = "hs"           # Significant wave height (m)
WAVE_DIR = "dirm"         # Mean wave direction (degrees from N)
WAVE_PER = "tm02"         # Wave period (seconds)

# Mesh geometry
MESH_LON = "mesh_node_lon"
MESH_LAT = "mesh_node_lat"
MESH_TRI = "mesh_face_node"


def get_fill_values(da):
    """Return the _FillValue and missing_value attrs of an xarray DataArray."""
    return (da.attrs.get("_FillValue", None), da.attrs.get("missing_value", None))


def mask_fill(arr, fill_values=()):
    """Replace fill values (from NetCDF attrs or legacy -999) with NaN."""
    arr = np.asarray(arr, dtype=np.float32)
    for fv in fill_values:
        if fv is None:
            continue
        arr[np.isclose(arr, float(fv), atol=0.5)] = np.nan
    # also catch legacy -999 fill in case it wasn't declared in attrs
    arr[np.isclose(arr, -999.0, atol=0.5)] = np.nan
    return arr


def store_size_mb(path):
    total = 0
    for dp, _, fnames in os.walk(path):
        for f in fnames:
            total += os.path.getsize(os.path.join(dp, f))
    return total / 1_048_576


# ── Clean previous output to avoid stale chunks ───────────────────────────────
if os.path.isdir(OUT_DIR):
    print(f"Removing old {OUT_DIR}/ …")
    shutil.rmtree(OUT_DIR)

# ── Open dataset ───────────────────────────────────────────────────────────────
print(f"Opening {NC_PATH} …")
ds = xr.open_dataset(NC_PATH)

lon = ds[MESH_LON].values.astype(np.float32)
lat = ds[MESH_LAT].values.astype(np.float32)
n_times = int(ds.sizes["time"])
n_nodes = int(lon.shape[0])

times_iso = [str(t)[:19] + "Z" for t in ds["time"].values.astype("datetime64[s]")]

print(f"  {n_nodes} nodes  •  {n_times} timesteps")
print(f"  Location: Rarotonga (Cook Island)")
print(f"  Time range: {times_iso[0]} → {times_iso[-1]}")

# ── Create root Zarr group ────────────────────────────────────────────────────
store = zarr.DirectoryStore(OUT_DIR)
root  = zarr.group(store, overwrite=True)

# zarr.umd.js (browser) cannot decode Blosc by default, so force raw chunks.
ZARR_OPTS = dict(compressor=None, order="C", overwrite=True)

# ── Mesh arrays (written once, no time dimension) ─────────────────────────────
root.create_dataset("lon", data=lon, chunks=False, dtype="f4", **ZARR_OPTS)
root.create_dataset("lat", data=lat, chunks=False, dtype="f4", **ZARR_OPTS)
print(f"  Wrote lon/lat  ({n_nodes} nodes)")

if MESH_TRI in ds.variables:
    tri = np.asarray(ds[MESH_TRI].values, dtype=np.int64)

    # UGRID face-node can come as (n_faces, 3) or (3, n_faces) — normalize to (n_faces, 3)
    if tri.ndim == 2 and tri.shape[1] == 3:
        pass  # already correct shape
    elif tri.ndim == 2 and tri.shape[0] == 3:
        tri = tri.T
    else:
        print(f"  Warning: unexpected triangle shape {tri.shape}")

    # Drop extra columns if quads or other polygons sneak in
    if tri.ndim == 2 and tri.shape[1] > 3:
        tri = tri[:, :3]

    # Convert 1-indexed UGRID to 0-indexed (SWAN uses 1-indexed)
    if tri.min() >= 1:
        tri = tri - 1

    tri = tri.astype(np.int32)
    # Drop degenerate faces (any node index < 0)
    tri = tri[(tri[:, 0] >= 0) & (tri[:, 1] >= 0) & (tri[:, 2] >= 0)]

    # Store as flat 1-D array (shape [n_tris*3]) so zarr.js 0.5.x returns a plain
    # Int32Array rather than a 2-D NestedArray (array-of-rows) which confused the
    # JS reshape loop and produced only ~1/3 of the triangles.
    root.create_dataset("triangles", data=tri.flatten(), chunks=False, dtype="i4", **ZARR_OPTS)
    print(f"  Wrote triangles  ({len(tri)} triangles, flat: {len(tri)*3} ints)")

# ── Root-level metadata (read once by the browser on startup) ─────────────────
root.attrs.update({
    "times": times_iso,
    "meta": {
        "source":       os.path.basename(NC_PATH),
        "location":     "Rarotonga (Cook Island)",
        "vector_u":     VECTOR_U,
        "vector_v":     VECTOR_V,
        "units":        "m/s",
        "wave_dir":     WAVE_DIR,
        "wave_per":     WAVE_PER,
        "wave_dir_units": "degrees",
        "wave_per_units": "seconds",
        "scalar":       SCALAR,
        "scalar_units": "metres",
        "n_times":      n_times,
        "n_nodes":      n_nodes,
        "mesh_lon":     MESH_LON,
        "mesh_lat":     MESH_LAT,
        "mesh_tri":     MESH_TRI,
    }
})

# ── Flow arrays: shape (n_times, n_nodes), 1 row per chunk ───────────────────
# One HTTP request per chunk = one timestep per variable fetch, same granularity
# as the old JSON approach but with binary efficiency.
CHUNK = (1, n_nodes)
chunk_kb = n_nodes * 4 / 1024   # float32: 4 bytes/value
print(f"\n  Chunk size: {chunk_kb:.0f} KB per variable per timestep")

u_arr      = root.create_dataset("u",        shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)
v_arr      = root.create_dataset("v",        shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)
scalar_arr = root.create_dataset("scalar",   shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)
wdir_arr   = root.create_dataset("wave_dir", shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)
wper_arr   = root.create_dataset("wave_per", shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)

# Pre-compute fill values for each variable (reads attrs, not data)
fu   = get_fill_values(ds[VECTOR_U])
fv   = get_fill_values(ds[VECTOR_V])
fhs  = get_fill_values(ds[SCALAR]) if SCALAR in ds.variables else ()
fwd  = get_fill_values(ds[WAVE_DIR]) if WAVE_DIR in ds.variables else ()
fwp  = get_fill_values(ds[WAVE_PER]) if WAVE_PER in ds.variables else ()

print(f"\nWriting {n_times} timesteps …")
for t in range(n_times):
    u_arr[t]      = mask_fill(ds[VECTOR_U].isel(time=t).values, fu)
    v_arr[t]      = mask_fill(ds[VECTOR_V].isel(time=t).values, fv)
    
    if SCALAR in ds.variables:
        scalar_arr[t] = mask_fill(ds[SCALAR].isel(time=t).values, fhs)
    
    if WAVE_DIR in ds.variables:
        # Convert wave direction from meteorological (from N) to math convention if needed
        wdir_arr[t] = mask_fill(ds[WAVE_DIR].isel(time=t).values, fwd)
    
    if WAVE_PER in ds.variables:
        wper_arr[t] = mask_fill(ds[WAVE_PER].isel(time=t).values, fwp)

    if t % 20 == 0 or t == n_times - 1:
        print(f"  t={t:>3}/{n_times-1}  ({store_size_mb(OUT_DIR):.1f} MB so far)")

total_mb = store_size_mb(OUT_DIR)
print(f"\n✓  Done.  Zarr store: {OUT_DIR}/  ({total_mb:.1f} MB total)")
print(f"   Arrays:  lon, lat, triangles, u, v, scalar, wave_dir, wave_per")
print(f"   Attrs:   times ({n_times} ISO strings), meta dict")
print(f"   Chunks:  1 timestep per HTTP fetch  ({chunk_kb:.0f} KB × 5 vars = {chunk_kb*5/1024:.1f} MB per step)")
print()
print("Serve with:")
print("  python3 -m http.server 8000")
print("Then open: http://localhost:8000/index_swan.html")
