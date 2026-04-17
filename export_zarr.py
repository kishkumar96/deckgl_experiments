"""export_zarr.py

Convert ForecastNiue_latest.nc → a Zarr v2 store (niue_forecast.zarr/).
Used by index_zarr.html instead of the 205 per-timestep JSON files.

Advantages over per-timestep JSON:
  • 1 HTTP directory tree instead of ~205 separate .json files
  • float32 binary chunks — ~5× smaller than JSON float text
  • Browser fetches only the chunks it needs (1 chunk = 1 timestep)
  • Zarr stores NaN natively — no manual fill-value handling in JS

Chunk layout: (1, n_nodes) means every HTTP request returns exactly one
timestep's worth of data for one variable — mirrors the old JSON granularity
while cutting per-request overhead.

Compression: intentionally off — zarr.umd.js 0.5.x has no Blosc/zstd codec
built in, so uncompressed chunks are safest for browser delivery.

Run:
    pip install zarr xarray netcdf4 numpy
    python3 export_zarr.py
"""

import os
import shutil
import numpy as np
import xarray as xr
import zarr

NC_PATH = r"/mnt/c/Users/kishank/Downloads/ForecastNiue_latest.nc"
OUT_DIR = "niue_forecast.zarr"

VECTOR_U = "u10"
VECTOR_V = "v10"
WAVE_U   = "transp_x"
WAVE_V   = "transp_y"
SCALAR   = "hs"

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

# ── Open dataset (dask not required; loop reads one timestep at a time) ───────
print(f"Opening {NC_PATH} …")
ds = xr.open_dataset(NC_PATH)

lon = ds[MESH_LON].values.astype(np.float32)
lat = ds[MESH_LAT].values.astype(np.float32)
n_times = int(ds.sizes["time"])
n_nodes = int(lon.shape[0])

times_iso = [str(t)[:19] + "Z" for t in ds["time"].values.astype("datetime64[s]")]

print(f"  {n_nodes} nodes  •  {n_times} timesteps")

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

    # UGRID face-node can come as (3, n_tris) — transpose to (n_tris, 3)
    if tri.ndim == 2 and tri.shape[0] == 3 and tri.shape[1] != 3:
        tri = tri.T

    # Drop extra columns if quads or other polygons sneak in
    if tri.ndim == 2 and tri.shape[1] > 3:
        tri = tri[:, :3]

    # Convert 1-indexed UGRID to 0-indexed
    if tri.min() == 1:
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
        "source":     os.path.basename(NC_PATH),
        "vector_u":   VECTOR_U,
        "vector_v":   VECTOR_V,
        "units":      "m/s",
        "wave_u":     WAVE_U,
        "wave_v":     WAVE_V,
        "wave_units": "W/m",
        "scalar":     SCALAR,
        "n_times":    n_times,
        "n_nodes":    n_nodes,
        "mesh_lon":   MESH_LON,
        "mesh_lat":   MESH_LAT,
        "mesh_tri":   MESH_TRI,
    }
})

# ── Flow arrays: shape (n_times, n_nodes), 1 row per chunk ───────────────────
# One HTTP request per chunk = one timestep per variable fetch, same granularity
# as the old JSON approach but with binary efficiency.
CHUNK = (1, n_nodes)
chunk_kb = n_nodes * 4 / 1024   # float32: 4 bytes/value
print(f"\n  Chunk size: {chunk_kb:.0f} KB per variable per timestep")

u_arr      = root.create_dataset("u",      shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)
v_arr      = root.create_dataset("v",      shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)
u_wave_arr = root.create_dataset("u_wave", shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)
v_wave_arr = root.create_dataset("v_wave", shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)
scalar_arr = root.create_dataset("scalar", shape=(n_times, n_nodes), chunks=CHUNK, dtype="f4", **ZARR_OPTS)

# Pre-compute fill values for each variable (reads attrs, not data)
fu   = get_fill_values(ds[VECTOR_U])
fv   = get_fill_values(ds[VECTOR_V])
fwu  = get_fill_values(ds[WAVE_U])
fwv  = get_fill_values(ds[WAVE_V])
fhs  = get_fill_values(ds[SCALAR]) if SCALAR in ds.variables else ()

print(f"\nWriting {n_times} timesteps …")
for t in range(n_times):
    u_arr[t]      = mask_fill(ds[VECTOR_U].isel(time=t).values, fu)
    v_arr[t]      = mask_fill(ds[VECTOR_V].isel(time=t).values, fv)
    u_wave_arr[t] = mask_fill(ds[WAVE_U].isel(time=t).values,   fwu)
    v_wave_arr[t] = mask_fill(ds[WAVE_V].isel(time=t).values,   fwv)
    if SCALAR in ds.variables:
        scalar_arr[t] = mask_fill(ds[SCALAR].isel(time=t).values, fhs)

    if t % 20 == 0 or t == n_times - 1:
        print(f"  t={t:>3}/{n_times-1}  ({store_size_mb(OUT_DIR):.1f} MB so far)")

total_mb = store_size_mb(OUT_DIR)
print(f"\n✓  Done.  Zarr store: {OUT_DIR}/  ({total_mb:.1f} MB total)")
print(f"   Arrays:  lon, lat, triangles, u, v, u_wave, v_wave, scalar")
print(f"   Attrs:   times ({n_times} ISO strings), meta dict")
print(f"   Chunks:  1 timestep per HTTP fetch  ({chunk_kb:.0f} KB × 5 vars = {chunk_kb*5/1024:.1f} MB per step)")
print()
print("Serve with:")
print("  python3 -m http.server 8000")
print("Then open: http://localhost:8000/index_zarr.html")
