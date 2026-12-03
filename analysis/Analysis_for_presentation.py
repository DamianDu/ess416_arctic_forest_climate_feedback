#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 07:37:28 2026

@author: sarahgleim
"""

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path

# define path
project_dir = Path("/Users/sarahgleim/Desktop/UZH/HS26/ESS416/Final_Project/ess416_arctic_forest_climate_feedback/nc_files/")


#%% for whole planet and Arctic circle


variables = ["PSL", "Z3", "U", "PRECT", "TREFHT", "T"]

labels = {
    "PSL": "Sea-level pressure [hPa]",
    "Z3": "Geopotential height (~500 hPa) [m]",
    "U": "Zonal wind (~250 hPa) [m/s]",
    "PRECT": "Precipitation [mm/day]",
    "TREFHT": "Air temperature at 2 m [°C]",
    "T": "Lower-troposphere temperature response [°C]"
}

colors = {
    "ref": "royalblue",
    "dense": "firebrick",
    "dense_global": "green"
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

def load_ensemble(experiment, lat_min, lat_max):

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

            # Select geographical region
            ds = ds.sel(
                lat=ds.lat[
                    (ds.lat >= lat_min) &
                    (ds.lat <= lat_max)
                ]
            )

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
            
           # Surface temperature: Kelvin -> Celsius
            trefht = ds["TREFHT"] - 273.15
            
            # Lower-tropospheric temperature reponse: Kelvin -> Celsius
            t = interpolate_pressure(ds, "T", 850) - 273.15
            
            fields = {
                "PSL": psl,
                "Z3": z3,
                "U": u,
                "PRECT": prect,
                "TREFHT": trefht,
                "T": t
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
# ARCTIC ENSEMBLES
# ==========================================

lat_min1 = 66.5
lat_max1 = 90

ref_arctic = load_ensemble("ref", lat_min1, lat_max1)

dense_arctic = load_ensemble("dense", lat_min1, lat_max1)

dense_global_arctic = load_ensemble(
    "dense_global", lat_min1, lat_max1
)

# Match common timestamps
ref_arctic, dense_arctic, dense_global_arctic = xr.align(
    ref_arctic,
    dense_arctic,
    dense_global_arctic,
    join="inner",
    exclude={"member"}
)

# ==========================================
# GLOBAL ENSEMBLES
# ==========================================

lat_min2 = -90
lat_max2 = 90

ref_global = load_ensemble("ref", lat_min2, lat_max2)

dense_earth = load_ensemble("dense", lat_min2, lat_max2)

dense_global_earth = load_ensemble(
    "dense_global", lat_min2, lat_max2
)

# Match common timestamps
ref_global, dense_earth, dense_global_earth = xr.align(
    ref_global,
    dense_earth,
    dense_global_earth,
    join="inner",
    exclude={"member"}
)

# ==========================================
# SOUTHERN HEMISPHERE ENSEMBLES
# ==========================================

lat_min3 = -90
lat_max3 = -45

ref_antarctic = load_ensemble("ref", lat_min3, lat_max3)

dense_antarctic = load_ensemble("dense", lat_min3, lat_max3)

dense_global_antarctic = load_ensemble(
    "dense_global", lat_min3, lat_max3
)

# Match common timestamps
ref_antarctic, dense_antarctic, dense_global_antarctic = xr.align(
    ref_antarctic,
    dense_antarctic,
    dense_global_antarctic,
    join="inner",
    exclude={"member"}
)


# ==========================================
# PLOT ALL ENSEMBLE MEMBERS
# ==========================================

def plot_ensemble(ref, dense, dense_global, region):

    days = np.arange(1, ref.sizes["time"] + 1)

    experiments = [
        ("ref", ref),
        ("dense", dense),
        ("dense_global", dense_global)
    ]

    experiment_labels = {
        "ref": "Reference",
        "dense": "Arctic forest densification",
        "dense_global": "Global forest densification"
    }

    fig, axes = plt.subplots(
        len(variables), 3,
        figsize=(15, 3.2 * len(variables)),
        sharex=True,
        sharey="row"
    )

    for i, var in enumerate(variables):

        for j, (experiment, data) in enumerate(experiments):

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

            # Ensemble statistics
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
                ax.set_title(experiment_labels[experiment])
                ax.legend()

            if j == 0:
                ax.set_ylabel(labels[var])

            if i == len(variables) - 1:
                ax.set_xlabel("Common daily record")

    fig.suptitle(
        f"{region} ensemble evolution – September 2100",
        fontsize=16
    )

    fig.tight_layout()

    # Save figure
    output_dir = project_dir.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_dir / f"{region.lower()}_ensemble.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.show()

#%% Arctic ensemble plots

plot_ensemble(
    ref_arctic,
    dense_arctic,
    dense_global_arctic,
    region="Arctic"
)

#%% Global ensemble plots

plot_ensemble(
    ref_global,
    dense_earth,
    dense_global_earth,
    region="Global"
)

#%% Antarctic ensemble plots

plot_ensemble(ref_antarctic, dense_antarctic, dense_global_antarctic, region= "Antarctic")

#%% Combined ensemble comparison

def plot_combined_ensemble(ref, dense, dense_global, region):

    days = np.arange(1, ref.sizes["time"] + 1)

    experiments = [
        ("ref", ref),
        ("dense", dense),
        ("dense_global", dense_global)
    ]

    experiment_labels = {
        "ref": "Reference",
        "dense": "Arctic forest densification",
        "dense_global": "Global forest densification"
    }

    fig, axes = plt.subplots(
        len(variables), 1,
        figsize=(12, 3 * len(variables)),
        sharex=True
    )

    for i, var in enumerate(variables):

        ax = axes[i]

        for experiment, data in experiments:

            color = colors[experiment]

            # Calculate ensemble mean and standard deviation
            mean = data[var].mean(dim="member")
            std = data[var].std(dim="member")

            # Plot ensemble mean
            ax.plot(
                days,
                mean,
                color=color,
                linewidth=2,
                label=experiment_labels[experiment]
            )

            # Plot ensemble spread
            ax.fill_between(
                days,
                mean - std,
                mean + std,
                color=color,
                alpha=0.12
            )

        ax.set_ylabel(labels[var])
        ax.set_title(var, loc="left", fontweight="bold")
        ax.grid(alpha=0.25)
        ax.set_xlim(days[0], days[-1])

        if i == 0:
            ax.legend(loc="best", fontsize=9)

        if i == len(variables) - 1:
            ax.set_xlabel("Common daily record")

    fig.suptitle(
        f"{region} ensemble comparison – September 2100",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    # Save figure
    output_dir = project_dir.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_dir / f"{region.lower()}_ensemble_combined.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.show()


#%% Combined Arctic comparison

plot_combined_ensemble(
    ref_arctic,
    dense_arctic,
    dense_global_arctic,
    region="Arctic"
)


#%% Combined global comparison

plot_combined_ensemble(
    ref_global,
    dense_earth,
    dense_global_earth,
    region="Global"
)

#%% Combined Antarctic comparison

plot_combined_ensemble(
    ref_antarctic,
    dense_antarctic,
    dense_global_antarctic, 
    region = "Antarctic"
)



#%% Select representative ensemble members

def select_representative_members(ref, dense, dense_global):

    experiments = {
        "ref": ref,
        "dense": dense,
        "dense_global": dense_global
    }

    selected_members = {}

    for experiment, data in experiments.items():

        selected_members[experiment] = {}

        print(f"\n{experiment.upper()}")
        print("-" * 45)

        for var in variables:

            # Daily ensemble mean
            ensemble_mean = data[var].mean(dim="member")

            # RMSE of each member relative to ensemble mean
            rmse = np.sqrt(
                ((data[var] - ensemble_mean)**2)
                .mean(dim="time", skipna=False)
            )

            # Member with lowest RMSE
            best_member = str(
                rmse.idxmin(dim="member").item()
            )

            selected_members[experiment][var] = best_member

            print(
                f"{var:8s}: member {best_member} | "
                f"RMSE = "
                f"{rmse.sel(member=best_member).item():.4f}"
            )

    return selected_members


# Representative members for Arctic analysis

selected_arctic = select_representative_members(
    ref_arctic,
    dense_arctic,
    dense_global_arctic
)


# Representative members for global analysis

selected_global = select_representative_members(
    ref_global,
    dense_earth,
    dense_global_earth
)

#%% Load spatial data for representative members

def load_spatial_member(
    experiment,
    member,
    variable,
    lat_min,
    lat_max
):

    files = sorted(
        project_dir.rglob(
            f"g1_2100_{experiment}_m{member}"
            ".cam.h1a.2100-09-*.nc"
        )
    )

    if len(files) != 1:
        raise ValueError(
            f"Expected one file for {experiment}, "
            f"member {member}; found {len(files)}"
        )

    print(
        f"Loading {experiment}, member {member}, "
        f"variable {variable}"
    )

    with xr.open_dataset(files[0]) as ds:

        # Select geographical region
        ds = ds.sel(
            lat=ds.lat[
                (ds.lat >= lat_min) &
                (ds.lat <= lat_max)
            ]
        )

        # Apply variable-specific conversions

        if variable == "PSL":
            field = ds["PSL"] / 100

        elif variable == "Z3":
            field = interpolate_pressure(ds, "Z3", 500)

        elif variable == "U":
            field = interpolate_pressure(ds, "U", 250)

        elif variable == "PRECT":
            field = ds["PRECT"] * 1000 * 86400

        elif variable == "TREFHT":
            field = ds["TREFHT"] - 273.15

        elif variable == "T":
            field = (
                interpolate_pressure(ds, "T", 850)
                - 273.15
            )

        else:
            raise ValueError(f"Unknown variable: {variable}")

        field = field.transpose("time", "lat", "lon")

        return field.load()

#%% Animation function

from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize
from cartopy.util import add_cyclic_point


# Colour maps for individual variables

cmaps = {
    "PSL": "viridis",
    "Z3": "viridis",
    "U": "RdBu_r",
    "PRECT": "Blues",
    "TREFHT": "coolwarm",
    "T": "coolwarm"
}


experiment_labels = {
    "ref": "Reference",
    "dense": "Arctic forest densification",
    "dense_global": "Global forest densification"
}


def animate_representative_members(
    variable,
    selected_members,
    region="Arctic",
    interval=500
):

    # Define region and map projection

    if region.lower() == "arctic":

        lat_min = 66.5
        lat_max = 90

        projection = ccrs.NorthPolarStereo()

    elif region.lower() == "global":

        lat_min = -90
        lat_max = 90

        projection = ccrs.Robinson()

    else:
        raise ValueError("Choose Arctic or Global")


    experiments = ["ref", "dense", "dense_global"]

    spatial_data = []

    # Load selected member for each experiment

    for experiment in experiments:

        member = selected_members[experiment][variable]

        field = load_spatial_member(
            experiment,
            member,
            variable,
            lat_min,
            lat_max
        )

        spatial_data.append(field)


    # Align common timestamps

    spatial_data = xr.align(
        *spatial_data,
        join="inner"
    )

    n_days = spatial_data[0].sizes["time"]

    if n_days == 0:
        raise ValueError("No common timestamps found")


    # ======================================
    # COMMON COLOUR SCALE
    # ======================================

    all_values = np.concatenate([
        field.values.ravel()
        for field in spatial_data
    ])

    all_values = all_values[np.isfinite(all_values)]

    if all_values.size == 0:
        raise ValueError("No finite data available")

    # Robust colour limits across all days and experiments
    vmin = np.percentile(all_values, 2)
    vmax = np.percentile(all_values, 98)

    # Symmetric colour scale for zonal wind
    if variable == "U":

        limit = max(abs(vmin), abs(vmax))

        vmin = -limit
        vmax = limit

    if variable == "PRECT":
        vmin = 0

    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)


    # ======================================
    # CREATE FIGURE
    # ======================================

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 6),
        subplot_kw={"projection": projection}
    )

    meshes = []

    for i, experiment in enumerate(experiments):

        ax = axes[i]

        field = spatial_data[i]

        member = selected_members[experiment][variable]

        if region.lower() == "arctic":

            ax.set_extent(
                [-180, 180, 66.5, 90],
                crs=ccrs.PlateCarree()
            )

        else:
            ax.set_global()

        ax.coastlines(
            resolution="110m",
            linewidth=0.6
        )

        ax.gridlines(
            linewidth=0.4,
            alpha=0.3,
            linestyle="--"
        )

        ax.set_title(
            f"{experiment_labels[experiment]}\n"
            f"Member {member}",
            fontsize=11,
            color=colors[experiment],
            fontweight="bold"
        )

        # Close longitude seam
        values, lon_cyclic = add_cyclic_point(
            field.isel(time=0).values,
            coord=field.lon.values
        )

        mesh = ax.pcolormesh(
            lon_cyclic,
            field.lat.values,
            np.ma.masked_invalid(values),
            transform=ccrs.PlateCarree(),
            cmap=cmaps[variable],
            norm=norm,
            shading="auto"
        )

        meshes.append(mesh)


    # Shared colour bar

    cbar = fig.colorbar(
        meshes[0],
        ax=axes.tolist(),
        orientation="horizontal",
        fraction=0.05,
        pad=0.08,
        shrink=0.75,
        extend="both"
    )

    cbar.set_label(labels[variable], fontsize=12)

    title = fig.suptitle(
        "",
        fontsize=16,
        fontweight="bold"
    )


    # ======================================
    # UPDATE ANIMATION
    # ======================================

    def update(frame):

        for i, field in enumerate(spatial_data):

            values, _ = add_cyclic_point(
                field.isel(time=frame).values,
                coord=field.lon.values
            )

            meshes[i].set_array(
                np.ma.masked_invalid(values).ravel()
            )

        date = str(
            spatial_data[0].time.values[frame]
        )[:10]

        title.set_text(
            f"{region} – {labels[variable]}\n"
            f"{date} | Day {frame + 1}/{n_days}"
        )

        return meshes + [title]


    # Initialise first frame
    update(0)

    ani = FuncAnimation(
        fig,
        update,
        frames=n_days,
        interval=interval,
        blit=False,
        repeat=True,
        cache_frame_data=False
    )

    plt.show()

    return ani

#%% Arctic animations

ani_psl_arctic = animate_representative_members(
    "PSL", selected_arctic, region="Arctic"
)

ani_z3_arctic = animate_representative_members(
    "Z3", selected_arctic, region="Arctic"
)

ani_u_arctic = animate_representative_members(
    "U", selected_arctic, region="Arctic"
)

ani_prect_arctic = animate_representative_members(
    "PRECT", selected_arctic, region="Arctic"
)

ani_trefht_arctic = animate_representative_members(
    "TREFHT", selected_arctic, region="Arctic"
)

ani_t_arctic = animate_representative_members(
    "T", selected_arctic, region="Arctic"
)

ani_psl_arctic.save(
    project_dir.parent / "figures" / "arctic_PLS.mp4",
    writer="ffmpeg",
    fps=2,
    dpi=200)

#%% Global animations

ani_psl_global = animate_representative_members(
    "PSL", selected_global, region="Global"
)

ani_z3_global = animate_representative_members(
    "Z3", selected_global, region="Global"
)

ani_u_global = animate_representative_members(
    "U", selected_global, region="Global"
)

ani_prect_global = animate_representative_members(
    "PRECT", selected_global, region="Global"
)

ani_trefht_global = animate_representative_members(
    "TREFHT", selected_global, region="Global"
)

ani_t_global = animate_representative_members(
    "T", selected_global, region="Global"
)

ani_psl_global.save(
    project_dir.parent / "figures" / "global_PLS.mp4",
    writer="ffmpeg",
    fps=2,
    dpi=200)

#%% Calculate spatial ensemble means

def load_spatial_ensemble_mean(
    experiment,
    variable,
    lat_min,
    lat_max
):

    files = sorted(
        project_dir.rglob(
            f"g1_2100_{experiment}_m*.cam.h1a.2100-09-*.nc"
        )
    )

    if not files:
        raise ValueError(f"No files found for {experiment}")

    members = [
        file.name.split("_m")[-1].split(".")[0]
        for file in files
    ]

    if len(members) != len(set(members)):
        raise ValueError("Multiple files per member found")

    fields = []

    for member in members:

        field = load_spatial_member(
            experiment,
            member,
            variable,
            lat_min,
            lat_max
        )

        field = field.expand_dims(member=[member])

        fields.append(field)

    # Combine all ensemble members
    ensemble = xr.concat(
        fields,
        dim="member",
        join="inner"
    )

    if ensemble.sizes["time"] == 0:
        raise ValueError("No common timestamps")

    # Calculate ensemble mean at every grid cell and day
    ensemble_mean = ensemble.mean(
        dim="member",
        skipna=False
    )

    print(
        f"Calculated {experiment} ensemble mean "
        f"for {variable} using {len(members)} members"
    )

    return ensemble_mean

#%% Animate ensemble-mean differences

from matplotlib.animation import FuncAnimation
from matplotlib.colors import TwoSlopeNorm
from cartopy.util import add_cyclic_point
import matplotlib.path as mpath


def animate_ensemble_differences(
    variable,
    region="Arctic",
    interval=500
):

    # ======================================
    # SELECT GEOGRAPHICAL REGION
    # ======================================

    if region.lower() == "arctic":

        lat_min = 66.5
        lat_max = 90

        projection = ccrs.NorthPolarStereo()

    elif region.lower() == "global":

        lat_min = -90
        lat_max = 90

        projection = ccrs.Robinson()

    else:

        raise ValueError("Choose Arctic or Global")


    # ======================================
    # LOAD SPATIAL ENSEMBLE MEANS
    # ======================================

    ref_mean = load_spatial_ensemble_mean(
        "ref", variable, lat_min, lat_max
    )

    dense_mean = load_spatial_ensemble_mean(
        "dense", variable, lat_min, lat_max
    )

    dense_global_mean = load_spatial_ensemble_mean(
        "dense_global", variable, lat_min, lat_max
    )

    # Match common timestamps
    ref_mean, dense_mean, dense_global_mean = xr.align(
        ref_mean,
        dense_mean,
        dense_global_mean,
        join="inner"
    )

    n_days = ref_mean.sizes["time"]

    if n_days == 0:
        raise ValueError("No common timestamps")


    # ======================================
    # CALCULATE DIFFERENCES
    # ======================================

    diff_arctic = dense_mean - ref_mean

    diff_global = dense_global_mean - ref_mean

    diff_additional = dense_global_mean - dense_mean

    differences = [
        diff_arctic,
        diff_global,
        diff_additional
    ]

    titles = [
        "Arctic dense − Reference",
        "Global dense − Reference",
        "Global dense − Arctic dense"
    ]


    # ======================================
    # COMMON SYMMETRIC COLOUR SCALE
    # ======================================

    all_values = np.concatenate([
        field.values.ravel()
        for field in differences
    ])

    all_values = all_values[np.isfinite(all_values)]

    if all_values.size == 0:
        raise ValueError("No finite values found")

    # Robust symmetric limits
    limit = np.percentile(
        np.abs(all_values),
        98
    )

    if limit == 0:
        limit = 1e-6

    norm = TwoSlopeNorm(
        vmin=-limit,
        vcenter=0,
        vmax=limit
    )

    # Positive anomalies = red
    # Negative anomalies = blue
    cmap = "RdBu_r"


    # ======================================
    # CREATE FIGURE
    # ======================================

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 6),
        subplot_kw={"projection": projection}
    )

    meshes = []

    for i, field in enumerate(differences):

        ax = axes[i]

        if region.lower() == "arctic":

            ax.set_extent(
                [-180, 180, 66.5, 90],
                crs=ccrs.PlateCarree()
            )

            # Circular boundary for polar maps
            theta = np.linspace(0, 2 * np.pi, 100)

            center = np.array([0.5, 0.5])
            radius = 0.5

            vertices = np.vstack([
                np.sin(theta),
                np.cos(theta)
            ]).T

            circle = mpath.Path(
                vertices * radius + center
            )

            ax.set_boundary(
                circle,
                transform=ax.transAxes
            )

        else:

            ax.set_global()

        ax.coastlines(
            resolution="110m",
            linewidth=0.6
        )

        ax.gridlines(
            linewidth=0.4,
            alpha=0.3,
            linestyle="--"
        )

        ax.set_title(
            titles[i],
            fontsize=12,
            fontweight="bold"
        )

        # Close longitude seam
        values, lon_cyclic = add_cyclic_point(
            field.isel(time=0).values,
            coord=field.lon.values
        )

        mesh = ax.pcolormesh(
            lon_cyclic,
            field.lat.values,
            np.ma.masked_invalid(values),
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            shading="auto"
        )

        meshes.append(mesh)


    # ======================================
    # SHARED COLOUR BAR
    # ======================================

    cbar = fig.colorbar(
        meshes[0],
        ax=axes.tolist(),
        orientation="horizontal",
        fraction=0.05,
        pad=0.08,
        shrink=0.75,
        extend="both"
    )

    cbar.set_label(
        f"Difference in {labels[variable]}",
        fontsize=12
    )

    title = fig.suptitle(
        "",
        fontsize=16,
        fontweight="bold"
    )


    # ======================================
    # UPDATE DAILY FRAMES
    # ======================================

    def update(frame):

        for i, field in enumerate(differences):

            values, _ = add_cyclic_point(
                field.isel(time=frame).values,
                coord=field.lon.values
            )

            meshes[i].set_array(
                np.ma.masked_invalid(values).ravel()
            )

        date = str(
            ref_mean.time.values[frame]
        )[:10]

        title.set_text(
            f"{region} ensemble-mean differences\n"
            f"{labels[variable]} | "
            f"{date} | Day {frame + 1}/{n_days}"
        )

        return meshes + [title]


    # Initialise first frame
    update(0)

    ani = FuncAnimation(
        fig,
        update,
        frames=n_days,
        interval=interval,
        blit=False,
        repeat=True,
        cache_frame_data=False
    )

    plt.show()

    return ani

#%% Arctic ensemble-mean difference animations

ani_diff_psl_arctic = animate_ensemble_differences(
    "PSL", region="Arctic"
)

ani_diff_z3_arctic = animate_ensemble_differences(
    "Z3", region="Arctic"
)

ani_diff_u_arctic = animate_ensemble_differences(
    "U", region="Arctic"
)

ani_diff_prect_arctic = animate_ensemble_differences(
    "PRECT", region="Arctic"
)

ani_diff_trefht_arctic = animate_ensemble_differences(
    "TREFHT", region="Arctic"
)

ani_diff_t_arctic = animate_ensemble_differences(
    "T", region="Arctic"
)

ani_diff_psl_arctic.save(
    project_dir.parent / "figures" / "arctic_PSL_difference.mp4",
    writer="ffmpeg",
    fps=2,
    dpi=200)

#%% Global ensemble-mean difference animations

ani_diff_psl_global = animate_ensemble_differences(
    "PSL", region="Global"
)

ani_diff_z3_global = animate_ensemble_differences(
    "Z3", region="Global"
)

ani_diff_u_global = animate_ensemble_differences(
    "U", region="Global"
)

ani_diff_prect_global = animate_ensemble_differences(
    "PRECT", region="Global"
)

ani_diff_trefht_global = animate_ensemble_differences(
    "TREFHT", region="Global"
)

ani_diff_t_global = animate_ensemble_differences(
    "T", region="Global"
)

ani_diff_psl_global.save(
    project_dir.parent / "figures" / "global_PSL_difference.mp4",
    writer="ffmpeg",
    fps=2,
    dpi=200)

#%% combine Arctic and worldwide view into one animation

from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.colors import Normalize, TwoSlopeNorm
from cartopy.util import add_cyclic_point
import matplotlib.path as mpath

output_dir = project_dir.parent / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

#%% Prepare spatial data for both regions

def prepare_combined_data(
    variable,
    mode="representative",
    same_member=True
):

    experiments = ["ref", "dense", "dense_global"]

    arctic_fields = []
    global_fields = []

    # ======================================
    # REPRESENTATIVE MEMBERS
    # ======================================

    if mode == "representative":

        arctic_titles = []
        global_titles = []

        for experiment in experiments:

            member_arctic = selected_arctic[experiment][variable]

            if same_member:
                member_global = member_arctic
            else:
                member_global = selected_global[experiment][variable]

            # Load global spatial field
            field_global = load_spatial_member(
                experiment,
                member_global,
                variable,
                -90,
                90
            )

            # Extract Arctic from the same member
            if same_member:

                field_arctic = field_global.sel(
                    lat=field_global.lat[
                        field_global.lat >= 66.5
                    ]
                )

            else:

                field_arctic = load_spatial_member(
                    experiment,
                    member_arctic,
                    variable,
                    66.5,
                    90
                )

            arctic_fields.append(field_arctic)
            global_fields.append(field_global)

            arctic_titles.append(
                f"{experiment_labels[experiment]}\n"
                f"Member {member_arctic}"
            )

            global_titles.append(
                f"{experiment_labels[experiment]}\n"
                f"Member {member_global}"
            )

    # ======================================
    # ENSEMBLE-MEAN DIFFERENCES
    # ======================================

    elif mode == "difference":

        ensemble_means = []

        for experiment in experiments:

            field = load_spatial_ensemble_mean(
                experiment,
                variable,
                -90,
                90
            )

            ensemble_means.append(field)

        ref_mean, dense_mean, dense_global_mean = xr.align(
            *ensemble_means,
            join="inner"
        )

        global_fields = [
            dense_mean - ref_mean,
            dense_global_mean - ref_mean,
            dense_global_mean - dense_mean
        ]

        # Extract Arctic region
        for field in global_fields:

            field_arctic = field.sel(
                lat=field.lat[field.lat >= 66.5]
            )

            arctic_fields.append(field_arctic)

        arctic_titles = [
            "Arctic dense − Reference",
            "Global dense − Reference",
            "Global dense − Arctic dense"
        ]

        global_titles = arctic_titles.copy()

    else:

        raise ValueError(
            "Mode must be 'representative' or 'difference'"
        )

    # ======================================
    # SYNCHRONISE ALL SIX MAPS
    # ======================================

    # Exclude spatial coordinates because
    # Arctic and global maps have different extents

    aligned = xr.align(
        *(arctic_fields + global_fields),
        join="inner",
        exclude={"lat", "lon"}
    )

    arctic_fields = list(aligned[:3])
    global_fields = list(aligned[3:])

    if arctic_fields[0].sizes["time"] == 0:
        raise ValueError("No common timestamps found")

    return (
        arctic_fields,
        global_fields,
        arctic_titles,
        global_titles
    )

#%% Combined animation function

def animate_arctic_global(
    variable,
    mode="representative",
    interval=500,
    same_member=True,
    shared_scale=True,
    save_mp4=False,
    dpi=150
):

    # ======================================
    # LOAD DATA
    # ======================================

    (
        arctic_fields,
        global_fields,
        arctic_titles,
        global_titles
    ) = prepare_combined_data(
        variable,
        mode=mode,
        same_member=same_member
    )

    n_days = arctic_fields[0].sizes["time"]

    fields = [
        arctic_fields,
        global_fields
    ]

    titles = [
        arctic_titles,
        global_titles
    ]

    # ======================================
    # COLOUR SCALE
    # ======================================

    def calculate_norm(field_list):

        values = np.concatenate([
            field.values.ravel()
            for field in field_list
        ])

        values = values[np.isfinite(values)]

        if values.size == 0:
            raise ValueError("No finite data available")

        if mode == "difference":

            limit = np.percentile(
                np.abs(values), 98
            )

            limit = max(limit, 1e-6)

            return TwoSlopeNorm(
                vmin=-limit,
                vcenter=0,
                vmax=limit
            )

        else:

            vmin = np.percentile(values, 2)
            vmax = np.percentile(values, 98)

            if variable == "U":

                limit = max(
                    abs(vmin),
                    abs(vmax),
                    1e-6
                )

                vmin = -limit
                vmax = limit

            elif variable == "PRECT":

                vmin = 0

            if vmax <= vmin:
                vmax = vmin + 1e-6

            return Normalize(
                vmin=vmin,
                vmax=vmax
            )

    if shared_scale:

        common_norm = calculate_norm(
            arctic_fields + global_fields
        )

        norms = [common_norm, common_norm]

    else:

        norms = [
            calculate_norm(arctic_fields),
            calculate_norm(global_fields)
        ]

    if mode == "difference":
        cmap = "RdBu_r"
    else:
        cmap = cmaps[variable]

    # ======================================
    # CREATE FIGURE
    # ======================================

    fig = plt.figure(figsize=(16, 10))

    gs = fig.add_gridspec(
        2, 3,
        left=0.06,
        right=0.94,
        bottom=0.10,
        top=0.86,
        wspace=0.10,
        hspace=0.30
    )

    axes = np.empty((2, 3), dtype=object)
    meshes = np.empty((2, 3), dtype=object)

    # Circular boundary for Arctic maps

    theta = np.linspace(
        0, 2 * np.pi, 100
    )

    vertices = np.column_stack([
        np.sin(theta),
        np.cos(theta)
    ])

    circle = mpath.Path(
        vertices * 0.5 + np.array([0.5, 0.5])
    )

    # ======================================
    # CREATE ALL SIX MAPS
    # ======================================

    for row in range(2):

        for col in range(3):

            # Arctic projection
            if row == 0:

                projection = ccrs.NorthPolarStereo()

            # Global projection
            else:

                projection = ccrs.Robinson()

            ax = fig.add_subplot(
                gs[row, col],
                projection=projection
            )

            axes[row, col] = ax

            if row == 0:

                ax.set_extent(
                    [-180, 180, 66.5, 90],
                    crs=ccrs.PlateCarree()
                )

                ax.set_boundary(
                    circle,
                    transform=ax.transAxes
                )

            else:

                ax.set_global()

            ax.coastlines(
                resolution="110m",
                linewidth=0.6
            )

            ax.gridlines(
                linewidth=0.4,
                alpha=0.3,
                linestyle="--"
            )

            ax.set_title(
                titles[row][col],
                fontsize=11,
                fontweight="bold"
            )

            field = fields[row][col]

            # Close longitude seam

            values, lon_cyclic = add_cyclic_point(
                field.isel(time=0).values,
                coord=field.lon.values
            )

            mesh = ax.pcolormesh(
                lon_cyclic,
                field.lat.values,
                np.ma.masked_invalid(values),
                transform=ccrs.PlateCarree(),
                cmap=cmap,
                norm=norms[row],
                shading="auto"
            )

            meshes[row, col] = mesh

    # ======================================
    # ROW LABELS
    # ======================================

    fig.text(
        0.025, 0.69,
        "ARCTIC CIRCLE",
        rotation=90,
        fontsize=13,
        fontweight="bold",
        ha="center",
        va="center"
    )

    fig.text(
        0.025, 0.30,
        "WHOLE PLANET",
        rotation=90,
        fontsize=13,
        fontweight="bold",
        ha="center",
        va="center"
    )

    # ======================================
    # COLOUR BARS
    # ======================================

    if mode == "difference":
        colorbar_label = f"Difference in {labels[variable]}"
    else:
        colorbar_label = labels[variable]

    if shared_scale:

        # One shared colour bar for all six maps

        cax = fig.add_axes([
            0.25, 0.055, 0.50, 0.022
        ])

        cbar = fig.colorbar(
            meshes[0, 0],
            cax=cax,
            orientation="horizontal",
            extend="both"
        )

        cbar.set_label(
            colorbar_label,
            fontsize=12
        )

    else:

        # Separate colour bars for each region

        for row in range(2):

            cbar = fig.colorbar(
                meshes[row, 0],
                ax=axes[row, :].tolist(),
                orientation="horizontal",
                fraction=0.04,
                pad=0.08,
                shrink=0.65,
                extend="both"
            )

            cbar.set_label(
                colorbar_label,
                fontsize=11
            )

    title = fig.suptitle(
        "",
        fontsize=17,
        fontweight="bold",
        y=0.97
    )

    # ======================================
    # UPDATE ANIMATION
    # ======================================

    def update(frame):

        for row in range(2):

            for col in range(3):

                field = fields[row][col]

                values, _ = add_cyclic_point(
                    field.isel(time=frame).values,
                    coord=field.lon.values
                )

                meshes[row, col].set_array(
                    np.ma.masked_invalid(values).ravel()
                )

        date = str(
            arctic_fields[0].time.values[frame]
        )[:10]

        if mode == "difference":

            heading = "Ensemble-mean differences"

        else:

            heading = "Representative ensemble members"

        title.set_text(
            f"{heading} – {labels[variable]}\n"
            f"{date} | Day {frame + 1}/{n_days}"
        )

        return list(meshes.ravel()) + [title]

    update(0)

    ani = FuncAnimation(
        fig,
        update,
        frames=n_days,
        interval=interval,
        blit=False,
        repeat=True,
        cache_frame_data=False
    )

    # ======================================
    # OPTIONAL MP4 EXPORT
    # ======================================

    if save_mp4:

        writer = FFMpegWriter(
            fps=1000 / interval,
            codec="libx264",
            bitrate=5000,
            extra_args=["-pix_fmt", "yuv420p"]
        )

        output_file = (
            output_dir /
            f"arctic_global_{variable}_{mode}.mp4"
        )

        print(f"Saving {output_file.name} ...")

        ani.save(
            output_file,
            writer=writer,
            dpi=dpi
        )

        print(f"Saved to {output_file}")

    plt.show()

    return ani

#%% Test representative psl animation

ani_psl_combined = animate_arctic_global(
    "PSL",
    mode="representative",
    interval=500,
    same_member=True,
    shared_scale=True,
    save_mp4=True
)


ani_psl_combined.save(
    project_dir.parent / "figures" / "combined_PSL.mp4",
    writer="ffmpeg",
    fps=2,
    dpi=200)

#%% Test ensemble-mean psl differences

ani_diff_psl_combined = animate_arctic_global(
    "PSL",
    mode="difference",
    interval=500,
    shared_scale=True,
    save_mp4=True
)

ani_diff_psl_combined.save(
    project_dir.parent / "figures" / "combined_PSL_difference.mp4",
    writer="ffmpeg",
    fps=2,
    dpi=200)

#%% PSL animation: Arctic, global and Antarctic

from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.colors import Normalize, TwoSlopeNorm
from cartopy.util import add_cyclic_point
import matplotlib.path as mpath


def animate_psl_three_regions(
    mode="representative",
    interval=500,
    shared_scale=True,
    save_mp4=True,
    dpi=150
):

    variable = "PSL"

    experiments = [
        "ref",
        "dense",
        "dense_global"
    ]

    # ======================================
    # LOAD DATA
    # ======================================

    if mode == "representative":

        fields = []
        titles = []

        experiment_names = {
            "ref": "Reference",
            "dense": "Arctic forest densification",
            "dense_global": "Global forest densification"
        }

        for experiment in experiments:

            # Use the Arctic-selected representative
            # member for all three geographical regions

            member = selected_arctic[experiment]["PSL"]

            field = load_spatial_member(
                experiment,
                member,
                "PSL",
                -90,
                90
            )

            fields.append(field)

            titles.append(
                f"{experiment_names[experiment]}\n"
                f"Member {member}"
            )

        fields = list(
            xr.align(*fields, join="inner")
        )

        heading = "Representative ensemble members"

        cmap = "viridis"

    elif mode == "difference":

        means = []

        for experiment in experiments:

            field = load_spatial_ensemble_mean(
                experiment,
                "PSL",
                -90,
                90
            )

            means.append(field)

        ref_mean, dense_mean, dense_global_mean = xr.align(
            *means,
            join="inner"
        )

        fields = [
            dense_mean - ref_mean,
            dense_global_mean - ref_mean,
            dense_global_mean - dense_mean
        ]

        titles = [
            "Arctic dense − Reference",
            "Global dense − Reference",
            "Global dense − Arctic dense"
        ]

        heading = "Ensemble-mean differences"

        cmap = "RdBu_r"

    else:

        raise ValueError(
            "Choose 'representative' or 'difference'"
        )

    n_days = fields[0].sizes["time"]

    if n_days == 0:
        raise ValueError("No common timestamps found")


    # ======================================
    # DEFINE GEOGRAPHICAL REGIONS
    # ======================================

    regions = [
        {
            "name": "Arctic Circle",
            "lat_min": 66.5,
            "lat_max": 90,
            "projection": ccrs.NorthPolarStereo()
        },
        {
            "name": "Whole planet",
            "lat_min": -90,
            "lat_max": 90,
            "projection": ccrs.Robinson()
        },
        {
            "name": "Antarctic Circle",
            "lat_min": -90,
            "lat_max": -66.5,
            "projection": ccrs.SouthPolarStereo()
        }
    ]


    # ======================================
    # COLOUR SCALES
    # ======================================

    def calculate_norm(field_list):

        values = np.concatenate([
            field.values.ravel()
            for field in field_list
        ])

        values = values[np.isfinite(values)]

        if values.size == 0:
            raise ValueError("No finite values found")

        if mode == "difference":

            limit = np.percentile(
                np.abs(values), 98
            )

            limit = max(limit, 1e-6)

            return TwoSlopeNorm(
                vmin=-limit,
                vcenter=0,
                vmax=limit
            )

        else:

            vmin = np.percentile(values, 2)
            vmax = np.percentile(values, 98)

            if vmax <= vmin:
                vmax = vmin + 1e-6

            return Normalize(
                vmin=vmin,
                vmax=vmax
            )


    if shared_scale:

        # Identical pressure scale for all nine maps

        norm = calculate_norm(fields)

        norms = [norm, norm, norm]

    else:

        # Independent scale for each geographical row

        norms = []

        for region in regions:

            regional_fields = []

            for field in fields:

                regional_field = field.sel(
                    lat=field.lat[
                        (field.lat >= region["lat_min"]) &
                        (field.lat <= region["lat_max"])
                    ]
                )

                regional_fields.append(regional_field)

            norms.append(
                calculate_norm(regional_fields)
            )


    # ======================================
    # CREATE FIGURE
    # ======================================

    fig = plt.figure(figsize=(16, 13))

    gs = fig.add_gridspec(
        3, 3,
        left=0.07,
        right=0.94,
        bottom=0.09,
        top=0.88,
        wspace=0.08,
        hspace=0.18,
        height_ratios=[1, 0.85, 1]
    )

    axes = np.empty((3, 3), dtype=object)
    meshes = np.empty((3, 3), dtype=object)


    # Circular boundary for both polar regions

    theta = np.linspace(
        0, 2 * np.pi, 200
    )

    vertices = np.column_stack([
        np.sin(theta),
        np.cos(theta)
    ])

    circle = mpath.Path(
        vertices * 0.5 + np.array([0.5, 0.5])
    )


    # ======================================
    # PREPARE CYCLIC LONGITUDE DATA
    # ======================================

    cyclic_fields = []
    cyclic_lons = []

    for field in fields:

        values, lon = add_cyclic_point(
            field.values,
            coord=field.lon.values,
            axis=-1
        )

        cyclic_fields.append(values)
        cyclic_lons.append(lon)


    # ======================================
    # CREATE ALL NINE MAPS
    # ======================================

    for row, region in enumerate(regions):

        for col in range(3):

            ax = fig.add_subplot(
                gs[row, col],
                projection=region["projection"]
            )

            axes[row, col] = ax

            # Arctic and Antarctic maps

            if row in [0, 2]:

                ax.set_extent(
                    [
                        -180,
                        180,
                        region["lat_min"],
                        region["lat_max"]
                    ],
                    crs=ccrs.PlateCarree()
                )

                ax.set_boundary(
                    circle,
                    transform=ax.transAxes
                )

            # Global maps

            else:

                ax.set_global()


            # Plot pressure field

            mesh = ax.pcolormesh(
                cyclic_lons[col],
                fields[col].lat.values,
                np.ma.masked_invalid(
                    cyclic_fields[col][0]
                ),
                transform=ccrs.PlateCarree(),
                cmap=cmap,
                norm=norms[row],
                shading="auto"
            )

            meshes[row, col] = mesh

            ax.coastlines(
                resolution="110m",
                linewidth=0.6,
                zorder=3
            )

            ax.gridlines(
                linewidth=0.4,
                alpha=0.3,
                linestyle="--"
            )

            # Column titles only above first row

            if row == 0:

                ax.set_title(
                    titles[col],
                    fontsize=12,
                    fontweight="bold",
                    pad=12
                )


    # ======================================
    # ROW LABELS
    # ======================================

    for row, region in enumerate(regions):

        position = axes[row, 0].get_position()

        y = (position.y0 + position.y1) / 2

        fig.text(
            0.025,
            y,
            region["name"].upper(),
            rotation=90,
            fontsize=13,
            fontweight="bold",
            ha="center",
            va="center"
        )


    # ======================================
    # COLOUR BAR
    # ======================================

    if mode == "difference":

        colorbar_label = (
            "Sea-level pressure difference [hPa]"
        )

    else:

        colorbar_label = (
            "Sea-level pressure [hPa]"
        )


    if shared_scale:

        cax = fig.add_axes([
            0.25, 0.045, 0.50, 0.018
        ])

        cbar = fig.colorbar(
            meshes[0, 0],
            cax=cax,
            orientation="horizontal",
            extend="both"
        )

        cbar.set_label(
            colorbar_label,
            fontsize=12
        )

    else:

        for row in range(3):

            cbar = fig.colorbar(
                meshes[row, 0],
                ax=axes[row, :].tolist(),
                orientation="vertical",
                fraction=0.025,
                pad=0.02,
                shrink=0.8,
                extend="both"
            )

            cbar.set_label(
                colorbar_label,
                fontsize=10
            )


    # ======================================
    # FIGURE TITLE
    # ======================================

    title = fig.suptitle(
        "",
        fontsize=18,
        fontweight="bold",
        y=0.975
    )


    # ======================================
    # UPDATE ANIMATION
    # ======================================

    def update(frame):

        for col in range(3):

            values = np.ma.masked_invalid(
                cyclic_fields[col][frame]
            )

            # Same daily pressure field in all
            # three geographical projections

            for row in range(3):

                meshes[row, col].set_array(
                    values.ravel()
                )

        date = str(
            fields[0].time.values[frame]
        )[:10]

        title.set_text(
            f"Sea-level pressure – {heading}\n"
            f"{date} | Day {frame + 1}/{n_days}"
        )

        return list(meshes.ravel()) + [title]


    update(0)

    ani = FuncAnimation(
        fig,
        update,
        frames=n_days,
        interval=interval,
        blit=False,
        repeat=True,
        cache_frame_data=False
    )


    # ======================================
    # SAVE AS MP4
    # ======================================

    if save_mp4:

        output_dir = (
            project_dir.parent /
            "figures" /
            "animations"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_file = (
            output_dir /
            f"PSL_arctic_global_antarctic_{mode}.mp4"
        )

        writer = FFMpegWriter(
            fps=1000 / interval,
            codec="libx264",
            bitrate=5000,
            extra_args=[
                "-pix_fmt", "yuv420p"
            ]
        )

        print(f"Saving {output_file.name} ...")

        ani.save(
            output_file,
            writer=writer,
            dpi=dpi
        )

        print(f"Saved to {output_file}")


    plt.show()

    return ani

#%% PSL representative members: all three regions

ani_psl_three_regions = animate_psl_three_regions(
    mode="representative",
    interval=500,
    shared_scale=True,
    save_mp4=True,
    dpi=150
)

ani_psl_three_regions.save(
    project_dir.parent / "figures" / "combined_PSL_with_Antarctic.mp4",
    writer="ffmpeg",
    fps=2,
    dpi=200)
#%% PSL ensemble-mean differences: all three regions

ani_psl_diff_three_regions = animate_psl_three_regions(
    mode="difference",
    interval=500,
    shared_scale=True,
    save_mp4=True,
    dpi=150
)

ani_psl_diff_three_regions.save(
    project_dir.parent / "figures" / "combined_PSL_with_Antarctic_difference.mp4",
    writer="ffmpeg",
    fps=2,
    dpi=200)

