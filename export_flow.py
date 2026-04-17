import json
import os
import numpy as np
import xarray as xr

NC_PATH = r"/mnt/c/Users/kishank/Downloads/ForecastNiue_latest.nc"

# choose which vector field to animate:
# - wind: u10 / v10 (m/s)
# - wave energy transport: transp_x / transp_y (W/m)
VECTOR_U = "u10"
VECTOR_V = "v10"

# wave energy transport vectors to export alongside wind
WAVE_U = "transp_x"
WAVE_V = "transp_y"

# optional scalar for coloring (not required for particles):
SCALAR = "hs"

def to_list(a):
    # convert numpy arrays to plain python lists for JSON
    return np.asarray(a).tolist()

def mask_fill(arr, fill=-999.0):
    arr = np.asarray(arr, dtype=np.float32)
    arr[np.abs(arr - fill) < 0.5] = np.nan
    return arr

ds = xr.open_dataset(NC_PATH)

lon_name = "mesh_node_lon"
lat_name = "mesh_node_lat"

if lon_name not in ds.variables or lat_name not in ds.variables:
    raise KeyError(f"Could not find {lon_name}/{lat_name} in dataset variables: {list(ds.variables)}")

lon = ds[lon_name].values.astype(np.float32)
lat = ds[lat_name].values.astype(np.float32)
n_times = ds.dims["time"]

# -- 1. Export mesh file once (lon, lat, triangles, timestamps) ----------------
print(f"Exporting mesh... ({len(lon)} nodes)")

# Decode time to ISO strings
times_iso = [str(t)[:19] + "Z" for t in ds["time"].values.astype("datetime64[s]")]

mesh_payload = {
    "lon": to_list(lon),
    "lat": to_list(lat),
    "times": times_iso,
    "meta": {
        "source": "ForecastNiue_latest.nc",
        "vector_u": VECTOR_U,
        "vector_v": VECTOR_V,
        "units": "m/s",
        "wave_u": WAVE_U,
        "wave_v": WAVE_V,
        "wave_units": "W/m",
        "scalar": SCALAR,
        "n_times": int(n_times),
    }
}

if "mesh_face_node" in ds.variables:
    tri = np.asarray(ds["mesh_face_node"].values, dtype=np.int32)
    if tri.min() == 1:
        tri = tri - 1
    mesh_payload["triangles"] = to_list(tri)
    print(f"  Triangles: {len(mesh_payload['triangles'])}")

with open("niue_mesh.json", "w") as f:
    json.dump(mesh_payload, f)
print(f"Wrote niue_mesh.json  ({os.path.getsize('niue_mesh.json')//1024} KB)")

# -- 2. Export per-timestep flow files -----------------------------------------
print(f"\nExporting {n_times} timesteps...")

for t in range(n_times):
    u      = mask_fill(ds[VECTOR_U].isel(time=t).values)
    v      = mask_fill(ds[VECTOR_V].isel(time=t).values)
    u_wave = mask_fill(ds[WAVE_U].isel(time=t).values)
    v_wave = mask_fill(ds[WAVE_V].isel(time=t).values)

    flow = {
        "meta": {"time_index": int(t), "time_iso": times_iso[t]},
        "u":      to_list(u),
        "v":      to_list(v),
        "u_wave": to_list(u_wave),
        "v_wave": to_list(v_wave),
    }

    if SCALAR in ds.variables:
        flow["scalar"] = to_list(mask_fill(ds[SCALAR].isel(time=t).values))

    fname = f"niue_flow_t{t}.json"
    with open(fname, "w") as f:
        json.dump(flow, f)

    if t % 20 == 0 or t == n_times - 1:
        print(f"  [{t+1:3d}/{n_times}] {fname}  ({os.path.getsize(fname)//1024} KB)  {times_iso[t]}")

print(f"\nDone -- {n_times} flow files + 1 mesh file written.")
