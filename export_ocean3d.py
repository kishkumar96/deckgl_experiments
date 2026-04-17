"""export_ocean3d.py

Convert v4_temp_salt_uv_z_fixed11.nc → a browser-safe Zarr v2 store.

Input: CROCO ocean model output interpolated to 9 z-levels.
       Curvilinear lat/lon grid (~690 × 650).

Output layout
─────────────
  niue_ocean3d.zarr/
    u/        shape (n_times, n_depths, OUT_H, OUT_W), chunks (1,1,H,W), float32
    v/        same
    .zattrs   lon/lat bbox, z_levels[] (metres), time ISO strings

The curvilinear grid is re-sampled onto a regular OUT_W × OUT_H lat/lon grid
using scipy linear triangulation interpolation (LinearNDInterpolator).
The triangulation is built once from the source curvilinear coordinates and
reused for all time/depth slices → much faster than calling griddata() in a loop.

Compression is intentionally OFF (zarr.umd.js 0.5.x cannot decode Blosc/Zstd
in the browser without custom codecs).

Run:
    pip install zarr xarray netcdf4 numpy scipy
    python3 export_ocean3d.py
"""

import os, shutil, time
import numpy as np
import xarray as xr
import zarr
from scipy.interpolate import LinearNDInterpolator

# ── Configuration ─────────────────────────────────────────────────────────────
NC_PATH = r"/mnt/c/Users/kishank/Downloads/v4_temp_salt_uv_z_fixed11.nc"
OUT_DIR = "niue_ocean3d.zarr"
OUT_W   = 512   # output grid width  (columns = longitude axis)
OUT_H   = 512   # output grid height (rows    = latitude  axis)

# ── Open dataset ──────────────────────────────────────────────────────────────
t0 = time.time()
print(f"Opening {NC_PATH} …")
ds = xr.open_dataset(NC_PATH)
print(f"  Variables : {list(ds.data_vars)}")
print(f"  Coords    : {list(ds.coords)}")
print(f"  Dimensions: {dict(ds.dims)}")

# ── Locate coordinate arrays ──────────────────────────────────────────────────
# CF-1.8 convention names are used by the NC metadata.  Try common variants.
def find_var(dataset, candidates):
    for name in candidates:
        if name in dataset:
            return name
    return None

lat_name = find_var(ds, ["latitude",  "lat",  "nav_lat", "y"])
lon_name = find_var(ds, ["longitude", "lon",  "nav_lon", "x"])
if lat_name is None or lon_name is None:
    raise KeyError(
        "Cannot find lat/lon coordinate arrays.  Please set lat_name / lon_name manually."
    )

lat2d = ds[lat_name].values.astype(np.float64)   # (690, 650)
lon2d = ds[lon_name].values.astype(np.float64)   # (690, 650)
print(f"  Lat array : {lat2d.shape}  ({lat2d.min():.4f} … {lat2d.max():.4f} °N)")
print(f"  Lon array : {lon2d.shape}  ({lon2d.min():.4f} … {lon2d.max():.4f} °E)")

lon_min, lon_max = float(lon2d.min()), float(lon2d.max())
lat_min, lat_max = float(lat2d.min()), float(lat2d.max())

# ── Identify depth dimension and z-level values ───────────────────────────────
u_dims = list(ds["u"].dims)        # e.g. ["time", "z", "y", "x"]
time_dim = u_dims[0]               # first dim is always "time" for CF files
z_dim    = u_dims[1]               # second dim is the vertical level

# Actual depth values
if z_dim in ds.coords:
    z_levels = [float(v) for v in ds[z_dim].values]
else:
    n_depths_raw = int(ds.dims[z_dim])
    z_levels = list(range(n_depths_raw))

n_times  = int(ds.dims[time_dim])
n_depths = int(ds.dims[z_dim])
times_iso = [
    str(t)[:19] + "Z"
    for t in ds["time"].values.astype("datetime64[s]")
]

print(f"  Timesteps : {n_times}  →  {times_iso}")
print(f"  Z dim     : '{z_dim}'  ({n_depths} levels)  {z_levels}")

# ── Build regular output grid ─────────────────────────────────────────────────
lon_lin = np.linspace(lon_min, lon_max, OUT_W)
lat_lin = np.linspace(lat_min, lat_max, OUT_H)
lon_out, lat_out = np.meshgrid(lon_lin, lat_lin)   # both (OUT_H, OUT_W)
dst_pts = np.column_stack([lon_out.ravel(), lat_out.ravel()])

# Source curvilinear grid points (common to all slices)
src_pts = np.column_stack([lon2d.ravel(), lat2d.ravel()])

# ── Pre-build Delaunay triangulation (done ONCE, reused for every slice) ──────
# We need at least one valid-data mask to find ocean points.  Use a single
# z-slice to determine which source points lie in the model domain.
print("\nBuilding Delaunay triangulation on source grid (done once) …")
t_tri = time.time()

# Build interpolator with dummy values just to get the triangulation;
# actual values are swapped per-slice via the same object.
# LinearNDInterpolator stores the Delaunay triangulation internally.
u_sample = ds["u"].isel(time=0, **{z_dim: 0}).values.astype(np.float32).ravel()
valid_init = np.isfinite(u_sample)
# Build with all source points so hull covers the full curvilinear extent.
# Points with NaN data are included but will produce NaN → filled later.
u_dummy = np.where(valid_init, u_sample, 0.0)

_interp_u = LinearNDInterpolator(src_pts, u_dummy, fill_value=np.nan)
_interp_v = LinearNDInterpolator(src_pts, u_dummy, fill_value=np.nan)

print(f"  Done in {time.time()-t_tri:.1f}s  (source pts: {len(src_pts):,})")

# ── Clean any previous output ─────────────────────────────────────────────────
if os.path.isdir(OUT_DIR):
    print(f"\nRemoving existing {OUT_DIR}/ …")
    shutil.rmtree(OUT_DIR)

# ── Create Zarr store ─────────────────────────────────────────────────────────
store = zarr.DirectoryStore(OUT_DIR)
root  = zarr.group(store, overwrite=True)
ZOPTS = dict(compressor=None, order="C", overwrite=True)

arr_u = root.create_dataset(
    "u", shape=(n_times, n_depths, OUT_H, OUT_W),
    chunks=(1, 1, OUT_H, OUT_W), dtype="f4", **ZOPTS
)
arr_v = root.create_dataset(
    "v", shape=(n_times, n_depths, OUT_H, OUT_W),
    chunks=(1, 1, OUT_H, OUT_W), dtype="f4", **ZOPTS
)

# ── Regrid and store all slices ───────────────────────────────────────────────
print(f"\nRe-gridding {n_times} × {n_depths} slices → {OUT_H}×{OUT_W} …")
for t in range(n_times):
    for z in range(n_depths):
        ts = time.time()

        u_raw = ds["u"].isel(time=t, **{z_dim: z}).values.astype(np.float32).ravel()
        v_raw = ds["v"].isel(time=t, **{z_dim: z}).values.astype(np.float32).ravel()

        valid = np.isfinite(u_raw) & np.isfinite(v_raw)
        if valid.sum() < 100:
            arr_u[t, z] = np.zeros((OUT_H, OUT_W), dtype=np.float32)
            arr_v[t, z] = np.zeros((OUT_H, OUT_W), dtype=np.float32)
            print(f"  t={t} z={z:2d}  — SKIPPED (< 100 valid pts)")
            continue

        # Swap values into the pre-triangulated interpolators
        _interp_u.values = np.where(valid, u_raw, 0.0).reshape(-1, 1).astype(np.double)
        _interp_v.values = np.where(valid, v_raw, 0.0).reshape(-1, 1).astype(np.double)

        u_out = _interp_u(dst_pts).reshape(OUT_H, OUT_W).astype(np.float32)
        v_out = _interp_v(dst_pts).reshape(OUT_H, OUT_W).astype(np.float32)

        # NaN = outside model domain (land / outside convex hull) → 0
        u_out = np.where(np.isfinite(u_out), u_out, 0.0)
        v_out = np.where(np.isfinite(v_out), v_out, 0.0)

        arr_u[t, z] = u_out.astype(np.float32)
        arr_v[t, z] = v_out.astype(np.float32)

        spd     = np.sqrt(u_out**2 + v_out**2)
        ocean   = spd > 1e-4
        vmax    = float(spd[ocean].max()) if ocean.any() else 0.0
        vmean   = float(spd[ocean].mean()) if ocean.any() else 0.0
        print(
            f"  t={t} z={z:2d} ({z_levels[z]:+6.1f}m)  "
            f"max={vmax:.3f}  mean={vmean:.3f} m/s  "
            f"[{time.time()-ts:.1f}s]"
        )

# ── Global metadata (read once by browser on startup) ─────────────────────────
root.attrs.update({
    "times":    times_iso,
    "z_levels": [round(float(z), 3) for z in z_levels],   # metres
    "lon_min":  round(lon_min, 6),
    "lon_max":  round(lon_max, 6),
    "lat_min":  round(lat_min, 6),
    "lat_max":  round(lat_max, 6),
    "grid_w":   OUT_W,
    "grid_h":   OUT_H,
    "n_times":  n_times,
    "n_depths": n_depths,
    "units":    "m/s",
    "source":   os.path.basename(NC_PATH),
})

# ── Summary ───────────────────────────────────────────────────────────────────
def dir_size_mb(path):
    total = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fs in os.walk(path)
        for f in fs
    )
    return total / 1_048_576

sz = dir_size_mb(OUT_DIR)
slice_mb = OUT_H * OUT_W * 4 / 1_048_576
total_s  = n_times * n_depths

print(f"\n✓  Wrote {OUT_DIR}/")
print(f"   Total store size   : {sz:.1f} MB")
print(f"   Per [t,z] slice    : {slice_mb:.2f} MB × 2 vars = {slice_mb*2:.2f} MB per HTTP fetch pair")
print(f"   Slices             : {total_s} × 2 = {total_s*2} zarr chunks")
print(f"   Elapsed            : {time.time()-t0:.0f}s")
