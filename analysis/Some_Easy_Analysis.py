#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 07:05:21 2026

@author: sarahgleim
"""


import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Load CESM output
ref_m01 = "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/g1_2100_ref_m01.cam.h0a.2100-09.nc"
ds = xr.open_dataset(ref_m01)

# Extract surface pressure and convert from Pa to hPa
ps = ds["PS"].isel(time=0) / 100

# Print statistics
print("Surface pressure statistics:")
print(f"Minimum: {float(ps.min()):.2f} hPa")
print(f"Maximum: {float(ps.max()):.2f} hPa")
print(f"Mean:    {float(ps.mean()):.2f} hPa")

# Create global map
fig = plt.figure(figsize=(14, 7))
ax = plt.axes(projection=ccrs.Robinson())
ax.set_global()

# Plot surface pressure
plot = ax.contourf(
    ds["lon"],
    ds["lat"],
    ps,
    levels=np.arange(500, 1051, 25),
    cmap="viridis",
    transform=ccrs.PlateCarree(),
    extend="both"
)

# Add geographical features
ax.coastlines(linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)
ax.gridlines(linestyle="--", alpha=0.3)

# Colorbar
cbar = plt.colorbar(
    plot, ax=ax, orientation="horizontal",
    pad=0.05, shrink=0.8
)
cbar.set_label("Surface pressure [hPa]")

plt.title("Surface Pressure – September 2100\nReference Simulation, Member 01")

plt.show()

#%% daily animation


import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point

# Load daily CESM output
filename = "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/g1_2100_ref_m01.cam.h1a.2100-09-02-00000.nc"
ds = xr.open_dataset(filename)

# Surface pressure in hPa
ps = (ds["PSL"] / 100).load()

lat = ds["lat"].values
lon = ds["lon"].values
time = ds["time"].values

# Avoid longitude gap
ps_cyclic, lon_cyclic = add_cyclic_point(
    ps.transpose("time", "lat", "lon").values,
    coord=lon
)

# Create figure
fig = plt.figure(figsize=(14, 8))
ax = plt.axes(projection=ccrs.Robinson())
ax.set_global()

ax.coastlines(linewidth=0.7)
ax.gridlines(linestyle="--", alpha=0.3)

# Plot initial day
plot = ax.pcolormesh(
    lon_cyclic,
    lat,
    ps_cyclic[0],
    cmap="viridis",
    vmin=500,
    vmax=1050,
    shading="auto",
    transform=ccrs.PlateCarree()
)

# Colour bar
cbar = fig.colorbar(
    plot,
    ax=ax,
    orientation="horizontal",
    pad=0.05,
    shrink=0.8
)
cbar.set_label("Surface pressure [hPa]")

title = ax.set_title("")

# Update plot for each day
def update(frame):
    plot.set_array(ps_cyclic[frame].ravel())

    date = str(time[frame])[:10]

    title.set_text(
        f"Daily Surface Pressure – {date}\n"
        f"Day {frame + 1}/{len(time)}"
    )

    return plot, title

# Create animation
ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(time),
    interval=500,
    blit=False,
    repeat=True
)

plt.show()


#%% same but for denser forests
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Load CESM output
dense_m01 = "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/g1_2100_dense_m01.cam.h0a.2100-09.nc"
ds = xr.open_dataset(dense_m01)

# Extract surface pressure and convert from Pa to hPa
ps = ds["PS"].isel(time=0) / 100

# Print statistics
print("Surface pressure statistics:")
print(f"Minimum: {float(ps.min()):.2f} hPa")
print(f"Maximum: {float(ps.max()):.2f} hPa")
print(f"Mean:    {float(ps.mean()):.2f} hPa")

# Create global map
fig = plt.figure(figsize=(14, 7))
ax = plt.axes(projection=ccrs.Robinson())
ax.set_global()

# Plot surface pressure
plot = ax.contourf(
    ds["lon"],
    ds["lat"],
    ps,
    levels=np.arange(500, 1051, 25),
    cmap="viridis",
    transform=ccrs.PlateCarree(),
    extend="both"
)

# Add geographical features
ax.coastlines(linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)
ax.gridlines(linestyle="--", alpha=0.3)

# Colorbar
cbar = plt.colorbar(
    plot, ax=ax, orientation="horizontal",
    pad=0.05, shrink=0.8
)
cbar.set_label("Surface pressure [hPa]")

plt.title("Surface Pressure – September 2100\nReference Simulation, Member 01")

plt.show()

#%% daily animation


import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point

# Load daily CESM output
daily_dense_m01 = "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/g1_2100_dense_m01.cam.h1a.2100-09-02-00000.nc"
ds = xr.open_dataset(daily_dense_m01)

# Surface pressure in hPa
ps1 = (ds["PSL"] / 100).load()
ps1 = ps1 - ps1.mean(dim="time")

lat = ds["lat"].values
lon = ds["lon"].values
time = ds["time"].values

# Avoid longitude gap
ps_cyclic, lon_cyclic = add_cyclic_point(
    ps.transpose("time", "lat", "lon").values,
    coord=lon
)

# Create figure
fig = plt.figure(figsize=(14, 8))
ax = plt.axes(projection=ccrs.Robinson())
ax.set_global()

ax.coastlines(linewidth=0.7)
ax.gridlines(linestyle="--", alpha=0.3)

# Plot initial day
plot = ax.pcolormesh(
    lon_cyclic,
    lat,
    ps_cyclic[0],
    cmap="viridis",
    vmin=800,
    vmax=1100,
    shading="auto",
    transform=ccrs.PlateCarree()
)

# Colour bar
cbar = fig.colorbar(
    plot,
    ax=ax,
    orientation="horizontal",
    pad=0.05,
    shrink=0.8
)
cbar.set_label("Surface pressure [hPa]")

title = ax.set_title("")

# Update plot for each day
def update(frame):
    plot.set_array(ps_cyclic[frame].ravel())

    date = str(time[frame])[:10]

    title.set_text(
        f"Daily Surface Pressure – {date}\n"
        f"Day {frame + 1}/{len(time)}"
    )

    return plot, title

# Create animation
ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(time),
    interval=500,
    blit=False,
    repeat=True
)

plt.show()

#%%

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point

plt.close("all")

# Load both simulations
ds_ref = xr.open_dataset(
    "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/g1_2100_ref_m01.cam.h1a.2100-09-02-00000.nc"
)

ds_dense = xr.open_dataset(
    "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/g1_2100_dense_m01.cam.h1a.2100-09-02-00000.nc"
)

# Select pressure variable
variable = "PSL"

# Convert Pa to hPa
psl_ref = (ds_ref[variable] / 100).load()
psl_dense = (ds_dense[variable] / 100).load()

# Ensure matching time steps and spatial grids
psl_ref, ps_dense = xr.align(
    psl_ref, psl_dense, join="exact"
)

lat = psl_ref.lat.values
lon = psl_ref.lon.values
time = psl_ref.time.values

# Add cyclic longitude
ref_cyclic, lon_cyclic = add_cyclic_point(
    psl_ref.transpose("time", "lat", "lon").values,
    coord=lon
)

dense_cyclic, _ = add_cyclic_point(
    ps_dense.transpose("time", "lat", "lon").values,
    coord=lon
)

# Mask invalid values
ref_cyclic = np.ma.masked_invalid(ref_cyclic)
dense_cyclic = np.ma.masked_invalid(dense_cyclic)

# Create two subplots
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 7),
    subplot_kw={"projection": ccrs.Robinson()}
)

# Shared colour scale
vmin = 800
vmax = 1050
cmap = "viridis"

# Configure both maps
for ax in axes:
    ax.set_global()
    ax.coastlines(linewidth=0.7)
    ax.gridlines(linestyle="--", alpha=0.3)

# Left: dense simulation
plot_dense = axes[0].pcolormesh(
    lon_cyclic,
    lat,
    dense_cyclic[0],
    cmap=cmap,
    vmin=vmin,
    vmax=vmax,
    shading="auto",
    transform=ccrs.PlateCarree()
)

axes[0].set_title("Dense – Member 01")

# Right: reference simulation
plot_ref = axes[1].pcolormesh(
    lon_cyclic,
    lat,
    ref_cyclic[0],
    cmap=cmap,
    vmin=vmin,
    vmax=vmax,
    shading="auto",
    transform=ccrs.PlateCarree()
)

axes[1].set_title("Reference – Member 01")

# Shared colour bar
cbar = fig.colorbar(
    plot_ref,
    ax=axes,
    orientation="horizontal",
    pad=0.08,
    shrink=0.7
)

cbar.set_label("Sea-Level pressure [hPa]")

# Shared title
title = fig.suptitle("", fontsize=16)

# Update both simulations simultaneously
def update(frame):

    plot_dense.set_array(dense_cyclic[frame].ravel())
    plot_ref.set_array(ref_cyclic[frame].ravel())

    date = str(time[frame])[:10]

    title.set_text(
        f"Daily Sea-Level Pressure – {date}\n"
        f"Day {frame + 1}/{len(time)}"
    )

    return plot_dense, plot_ref, title

# Animate
ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(time),
    interval=500,
    blit=False,
    repeat=True
)

plt.show()

#%% plot all ensemble members


import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

variable = "PSL"

def load_ensemble(experiment):

    files = sorted(glob(
        f"/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/g1_2100_{experiment}_m*.cam.h1a.2100-09-*.nc"
    ))

    members = []

    for file in files:

        member = file.split("_m")[-1].split(".")[0]

        with xr.open_dataset(file) as ds:

            pressure = ds[variable] / 100

            # Latitude weighting for global mean
            weights = np.cos(np.deg2rad(ds.lat))

            global_mean = pressure.weighted(weights).mean(
                dim=["lat", "lon"]
            ).load()

        global_mean = global_mean.expand_dims(
            member=[member]
        )

        members.append(global_mean)

        print(f"Loaded {experiment}, member {member}")

    if not members:
        raise ValueError(f"No files found for {experiment}")

    return xr.concat(members, dim="member", join="inner")


# Load ensembles
ref = load_ensemble("ref")
dense = load_ensemble("dense")

# Match common time steps
ref, dense = xr.align(
    ref, dense,
    join="inner",
    exclude={"member"}
)

# Plot
fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5),
    sharey=True
)

for ax, data, name, color in zip(
    axes,
    [dense, ref],
    ["Dense", "Reference"],
    ["firebrick", "royalblue"]
):

    days = np.arange(1, data.sizes["time"] + 1)

    # Individual members
    for member in data.member.values:

        ax.plot(
            days,
            data.sel(member=member),
            color=color,
            alpha=0.3,
            linewidth=1
        )

    # Ensemble statistics
    mean = data.mean(dim="member")
    std = data.std(dim="member")

    ax.plot(
        days,
        mean,
        color=color,
        linewidth=2.5,
        label="Ensemble mean"
    )

    ax.fill_between(
        days,
        mean - std,
        mean + std,
        color=color,
        alpha=0.15,
        label="±1 standard deviation"
    )

    ax.set_title(f"{name} ensemble")
    ax.set_xlabel("Simulation day")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Global mean PSL [hPa]")

plt.suptitle("Ensemble evolution – September 2100")
plt.tight_layout()
plt.show()

#%% just for the arctic circle

variable = "U"

def load_ensemble(experiment):

    files = sorted(glob(
        f"/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/g1_2100_{experiment}_m*.cam.h1a.2100-09-*.nc"
    ))

    members = []

    for file in files:

        member = file.split("_m")[-1].split(".")[0]

        with xr.open_dataset(file) as ds:
            
            lat_min = 66.5
            lat_max = 90

            # Select Arctic Circle
            pressure = ds[variable].where(
                (ds.lat >= lat_min) &
                (ds.lat <= lat_max),
                drop=True
                ) / 100

            # Area weighting
            weights = np.cos(np.deg2rad(pressure.lat))

            regional_mean = pressure.weighted(weights).mean(
                dim=["lat", "lon"]
            ).load()

        regional_mean = regional_mean.expand_dims(
            member=[member]
        )

        members.append(regional_mean)

        print(f"Loaded {experiment}, member {member}")

    if not members:
        raise ValueError(f"No files found for {experiment}")

    return xr.concat(members, dim="member", join="inner")


# Load ensembles
ref = load_ensemble("ref")
dense = load_ensemble("dense")

# Match common time steps
ref, dense = xr.align(
    ref, dense,
    join="inner",
    exclude={"member"}
)

# Plot
fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5),
    sharey=True
)

for ax, data, name, color in zip(
    axes,
    [dense, ref],
    ["Dense", "Reference"],
    ["firebrick", "royalblue"]
):

    days = np.arange(1, data.sizes["time"] + 1)

    # Individual members
    for member in data.member.values:

        ax.plot(
            days,
            data.sel(member=member),
            color=color,
            alpha=0.3,
            linewidth=1
        )

    # Ensemble statistics
    mean = data.mean(dim="member")
    std = data.std(dim="member")

    ax.plot(
        days,
        mean,
        color=color,
        linewidth=2.5,
        label="Ensemble mean"
    )

    ax.fill_between(
        days,
        mean - std,
        mean + std,
        color=color,
        alpha=0.15,
        label="±1 standard deviation"
    )

    ax.set_title(f"{name} ensemble")
    ax.set_xlabel("Simulation day")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Arctic circle mean PSL [hPa]")

plt.suptitle("Arctic ensemble evolution – September 2100")
plt.tight_layout()
plt.show()

#%% Arctic ensemble analysis: PSL, Z3, U, PRECT
from pathlib import Path
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

# ==========================================
# SETTINGS
# ==========================================
project_dir = Path("/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/")
lat_min = 66.5
lat_max = 90

variables = ["PSL", "Z3", "U", "PRECT"]

labels = {
    "PSL": "Sea-level pressure [hPa]",
    "Z3": "Geopotential height (~500 hPa) [m]",
    "U": "Zonal wind (~250 hPa) [m/s]",
    "PRECT": "Precipitation [mm/day]"
}

colors = {
    "ref": "royalblue",
    "dense": "firebrick"
}

# ==========================================
# INTERPOLATION TO PRESSURE LEVELS
# ==========================================

def interpolate_pressure(ds, variable, target_hpa):

    # Select nearest nominal model level
    field = ds[variable].sel(
        lev=target_hpa,
        method="nearest"
    )

    actual_level = float(field.lev.values)

    print(
        f"{variable}: target = {target_hpa} hPa, "
        f"selected nominal level = {actual_level:.2f} hPa"
    )

    # Remove scalar lev coordinate
    field = field.drop_vars("lev")

    return field


# ==========================================
# LOAD ENSEMBLE MEMBERS
# ==========================================

from pathlib import Path

project_dir = Path(
    "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/"
)

def load_ensemble(experiment):

    files = sorted(
        project_dir.rglob(
            f"g1_2100_{experiment}_m*.cam.h1a.2100-09-*.nc"
        )
    )

    print(f"Found {len(files)} files for {experiment}")

    if not files:
        raise ValueError(f"No files found for {experiment}")

    members = []

    for file in files:

        member = file.name.split("_m")[-1].split(".")[0]

        print(f"Opening {file.name}")

        with xr.open_dataset(file) as ds:

            # Continue with the previous script

            # Use CAM latitude weights if available
            if "gw" in ds:
                weights = ds["gw"]
            else:
                weights = np.cos(np.deg2rad(ds.lat))

            # Sea-level pressure: Pa -> hPa
            psl = ds["PSL"] / 100

            # Geopotential height at 500 hPa
            z3 = interpolate_pressure(ds, "Z3", 500)

            # Zonal wind at 250 hPa
            u = interpolate_pressure(ds, "U", 250)

            # Precipitation: m/s -> mm/day
            prect = ds["PRECT"] * 1000 * 86400

            fields = {
                "PSL": psl,
                "Z3": z3,
                "U": u,
                "PRECT": prect
            }

            regional = {}

            for var, field in fields.items():

                regional[var] = field.weighted(
                    weights
                ).mean(
                    dim=["lat", "lon"]
                ).load()

            member_ds = xr.Dataset(regional)

            member_ds = member_ds.expand_dims(
                member=[member]
            )

            members.append(member_ds)

        print(f"Loaded {experiment}, member {member}")

    if not members:
        raise ValueError(f"No files found for {experiment}")

    result = xr.concat(
        members,
        dim="member",
        join="inner"
    )

    if result.sizes["time"] == 0:
        raise ValueError(
            f"No common timestamps within {experiment}"
        )

    if len(np.unique(result.member.values)) != result.sizes["member"]:
        raise ValueError(
            "Multiple files per member found. "
            "Combine them along time first."
        )

    return result


# ==========================================
# LOAD BOTH EXPERIMENTS
# ==========================================

ref = load_ensemble("ref")
dense = load_ensemble("dense")

# Match common timestamps
ref, dense = xr.align(
    ref,
    dense,
    join="inner",
    exclude={"member"}
)

if ref.sizes["time"] == 0:
    raise ValueError("No common timestamps between experiments")

print("\nReference members:", ref.member.values)
print("Dense members:", dense.member.values)
print("Common days:", ref.sizes["time"])

days = np.arange(1, ref.sizes["time"] + 1)

# ==========================================
# PLOT ALL ENSEMBLE MEMBERS
# ==========================================

fig, axes = plt.subplots(
    4, 2,
    figsize=(15, 13),
    sharex=True,
    sharey="row"
)

for i, var in enumerate(variables):

    for j, (experiment, data) in enumerate([
        ("dense", dense),
        ("ref", ref)
    ]):

        ax = axes[i, j]
        color = colors[experiment]

        # Individual ensemble members
        for member in data.member.values:

            ax.plot(
                days,
                data[var].sel(member=member),
                color=color,
                alpha=0.3,
                linewidth=0.9
            )

        # Ensemble mean and standard deviation
        mean = data[var].mean(dim="member")
        std = data[var].std(dim="member")

        ax.plot(
            days,
            mean,
            color=color,
            linewidth=2.5,
            label="Ensemble mean"
        )

        ax.fill_between(
            days,
            mean - std,
            mean + std,
            color=color,
            alpha=0.15,
            label="±1 standard deviation"
        )

        ax.grid(alpha=0.25)

        if i == 0:
            ax.set_title(
                f"{experiment.capitalize()} ensemble"
            )
            ax.legend()

        if j == 0:
            ax.set_ylabel(labels[var])

        if i == len(variables) - 1:
            ax.set_xlabel("Common daily record")

fig.suptitle(
    "Arctic ensemble evolution – September 2100",
    fontsize=16
)

plt.tight_layout()
plt.show()

# save plot

fig.savefig(
    "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/figures/arctic_ensemble.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)


#%% Find representative ensemble members

def find_representative(data):

    scores = []

    for var in variables:

        field = data[var]

        if not np.isfinite(field.values).all():
            raise ValueError(
                f"Missing or invalid values in {var}"
            )

        # Daily ensemble mean
        mean = field.mean(dim="member")

        # Deviation from ensemble mean
        deviation = field - mean

        # Characteristic ensemble spread
        scale = np.sqrt(
            (deviation**2).mean(
                dim=["member", "time"]
            )
        )

        # Avoid division by zero
        if float(scale) == 0:
            print(f"No ensemble spread in {var}")
            continue

        # Normalised mean squared error
        score = (
            (deviation / scale)**2
        ).mean(dim="time")

        scores.append(
            score.expand_dims(variable=[var])
        )

    if not scores:
        raise ValueError("All members are identical")

    # Combine scores across variables
    scores = xr.concat(scores, dim="variable")

    combined_score = np.sqrt(
        scores.mean(dim="variable")
    )

    # Member with smallest combined error
    best_member = combined_score.idxmin(
        dim="member"
    ).item()

    return best_member, combined_score


# Representative member for each experiment
best_ref, scores_ref = find_representative(ref)
best_dense, scores_dense = find_representative(dense)

print("\nRepresentative members:")
print("Reference:", best_ref)
print("Dense:", best_dense)

print("\nReference member scores:")
print(scores_ref.to_series().sort_values())

print("\nDense member scores:")
print(scores_dense.to_series().sort_values())


#%% Daily time series of representative members

fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 12),
    sharex=True
)

for ax, var in zip(axes, variables):

    # Representative members
    selected_ref = ref[var].sel(member=best_ref)
    selected_dense = dense[var].sel(member=best_dense)

    # Ensemble means
    mean_ref = ref[var].mean(dim="member")
    mean_dense = dense[var].mean(dim="member")

    # Ensemble standard deviations
    std_ref = ref[var].std(dim="member")
    std_dense = dense[var].std(dim="member")

    # Reference ensemble spread
    ax.fill_between(
        days,
        mean_ref - std_ref,
        mean_ref + std_ref,
        color="royalblue",
        alpha=0.10
    )

    # Dense ensemble spread
    ax.fill_between(
        days,
        mean_dense - std_dense,
        mean_dense + std_dense,
        color="firebrick",
        alpha=0.10
    )

    # Reference ensemble mean
    ax.plot(
        days,
        mean_ref,
        color="royalblue",
        linestyle="--",
        linewidth=1.5,
        label="Reference ensemble mean"
    )

    # Dense ensemble mean
    ax.plot(
        days,
        mean_dense,
        color="firebrick",
        linestyle="--",
        linewidth=1.5,
        label="Dense ensemble mean"
    )

    # Representative reference member
    ax.plot(
        days,
        selected_ref,
        color="royalblue",
        linewidth=2,
        label=f"Reference m{best_ref}"
    )

    # Representative dense member
    ax.plot(
        days,
        selected_dense,
        color="firebrick",
        linewidth=2,
        label=f"Dense m{best_dense}"
    )

    ax.set_ylabel(labels[var])
    ax.grid(alpha=0.25)

axes[0].legend(
    loc="best",
    ncol=2,
    fontsize=9
)

axes[-1].set_xlabel("Common daily record")

fig.suptitle(
    "Representative Arctic ensemble members\n"
    f"Dense m{best_dense} vs Reference m{best_ref}",
    fontsize=15
)

plt.tight_layout()
plt.show()

fig.savefig(
    "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/figures/arctic_ensemble_best_member.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)


#%% Dense minus reference ensemble mean

fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 10),
    sharex=True
)

for ax, var in zip(axes, variables):

    difference = (
        dense[var].mean(dim="member")
        - ref[var].mean(dim="member")
    )

    ax.plot(
        days,
        difference,
        color="black",
        linewidth=2
    )

    ax.fill_between(
        days,
        0,
        difference,
        where=(difference >= 0),
        color="firebrick",
        alpha=0.3,
        interpolate=True
    )

    ax.fill_between(
        days,
        0,
        difference,
        where=(difference < 0),
        color="royalblue",
        alpha=0.3,
        interpolate=True
    )

    ax.axhline(
        0,
        color="grey",
        linestyle="--"
    )

    ax.set_ylabel("Δ " + labels[var])
    ax.grid(alpha=0.25)

axes[-1].set_xlabel("Common daily record")

fig.suptitle(
    "Arctic response to doubled forest density\n"
    "Dense − Reference ensemble mean",
    fontsize=15
)

plt.tight_layout()
plt.show()

fig.savefig(
    "/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/figures/arctic_emean_differences.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)
