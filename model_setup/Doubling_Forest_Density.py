#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 08:16:00 2026

@author: sarahgleim
"""


cd $SCRATCH

cat > dense_forest.py <<'EOF'
import os
import numpy as np
from pathlib import Path
from netCDF4 import Dataset

# ==========================================
# EXPERIMENT SETTINGS
# ==========================================

FACTOR = 2.0
LAT_MIN = 66.56

# Standard CLM boreal tree PFT indices:
# 2 = Needleleaf evergreen boreal tree
# 3 = Needleleaf deciduous boreal tree
# 8 = Broadleaf deciduous boreal tree

BOREAL_PFTS = [2, 3, 8]

restart_dir = (
    Path(os.environ["SCRATCH"])
    / "rest_2100-09-01_dense"
)

# ==========================================
# FIND THE CLM RESTART FILE
# ==========================================

files = list(restart_dir.glob("*.clm2.r.*.nc"))

if len(files) != 1:
    raise RuntimeError(
        f"Expected one CLM restart file, found {len(files)}"
    )

restart_file = files[0]

if restart_file.is_symlink():
    raise RuntimeError(
        "Restart file is a symbolic link. "
        "Do not modify the original restart!"
    )

print("Restart file:", restart_file)

# ==========================================
# MODIFY BOREAL FOREST
# ==========================================

with Dataset(restart_file, "r+") as ds:

    # Prevent accidental repeated multiplication
    if "dense_forest_factor" in ds.ncattrs():
        raise RuntimeError(
            "This restart file has already been modified!"
        )

    # Read vegetation type, latitude and weight
    pft = ds.variables["pfts1d_itypveg"][:]
    lat = ds.variables["pfts1d_lat"][:]
    weight = ds.variables["pfts1d_wtxy"][:]

    # Select active boreal trees north of Arctic Circle
    mask = (
        np.isin(np.ma.filled(pft, -1), BOREAL_PFTS)
        & np.ma.filled(lat >= LAT_MIN, False)
        & np.ma.filled(lat <= 90.0, False)
        & np.ma.filled(weight > 0, False)
    )

    count = np.count_nonzero(mask)

    print("Selected PFT entries:", count)

    if count == 0:
        raise RuntimeError("No boreal forest selected!")

    print("Minimum latitude:", lat[mask].min())
    print("Maximum latitude:", lat[mask].max())

    for pft_id in BOREAL_PFTS:
        print(
            "PFT", pft_id, ":",
            np.count_nonzero(
                mask & np.ma.filled(pft == pft_id, False)
            )
        )

    # Variables to double
    variables = ["leafc", "leafn"]

    # Validate all variables before writing
    original = {}

    for name in variables:

        if name not in ds.variables:
            raise RuntimeError(f"Missing variable: {name}")

        var = ds.variables[name]

        if var.dimensions != ("pft",):
            raise RuntimeError(
                f"Unexpected dimensions for {name}: "
                f"{var.dimensions}"
            )

        data = var[:]

        if data.shape != mask.shape:
            raise RuntimeError(f"Shape mismatch: {name}")

        selected = data[mask]

        if np.any(np.ma.getmaskarray(selected)):
            raise RuntimeError(f"Masked values in {name}")

        if not np.all(np.isfinite(selected)):
            raise RuntimeError(f"Invalid values in {name}")

        if np.any(selected < 0):
            raise RuntimeError(f"Negative values in {name}")

        original[name] = data.copy()

    # Double leaf carbon and nitrogen
    for name in variables:

        data = original[name].copy()

        before = data[mask].mean()

        data[mask] *= FACTOR

        ds.variables[name][:] = data

        after = data[mask].mean()

        print(f"\n{name}:")
        print(f"  Mean before: {before:.6f}")
        print(f"  Mean after:  {after:.6f}")

    # Record modification in file metadata
    ds.setncattr("dense_forest_factor", FACTOR)
    ds.setncattr("dense_forest_lat_min", LAT_MIN)
    ds.setncattr("dense_forest_pfts", "2,3,8")
    ds.setncattr("dense_forest_variables", "leafc,leafn")

print("\nForest modification completed successfully.")
EOF
