import numpy as np
import matplotlib.pyplot as plt

from upvfab_design_tools.core.materials import (
    SILICON_NITRIDE_O_BAND,
    THERMAL_SILICON_DIOXIDE_O_BAND,
)

from upvfab_design_tools.core.waveguides import strip_waveguide
from upvfab_design_tools.modesolver import Tidy3DModeSolver


# PARAMETERS

lambda_0 = 1.31
wl = np.linspace(1.29, 1.32, 20)


# CROSS SECTION

xs = strip_waveguide(
    width=1.0,
    height=0.3,
    core_material=SILICON_NITRIDE_O_BAND,
    background_material=THERMAL_SILICON_DIOXIDE_O_BAND,
    name="strip_waveguide-o-band",
)


# MODE SOLVER

solver = Tidy3DModeSolver(
    min_steps_per_wvl=45,
    reference_material=THERMAL_SILICON_DIOXIDE_O_BAND,
    filter_guided=True,
    guided_tolerance=1e-2,
    group_index_step=False,
    reference_wavelength_um=lambda_0,
)


# WAVELENGTH SWEEP

neff = []

for i, wavelength in enumerate(wl):

    result = solver.solve(
        cross_section=xs,
        wavelength_um=float(wavelength),
        num_modes=1,
    )

    te_modes = [
        mode for mode in result.modes
        if mode.te_fraction > 0.5
    ]

    mode = max(te_modes, key=lambda m: np.real(m.neff))

    neff.append(np.real(mode.neff))

    print(
        f"[{i+1}/{len(wl)}] "
        f"Lambda = {wavelength*1000:.2f} nm | "
        f"neff = {neff[-1]:.8f}",
        flush=True,
    )

neff = np.array(neff)


# GROUP INDEX

ng = neff - wl * np.gradient(neff, wl, edge_order=2)


# RESULTS

idx = np.argmin(np.abs(wl - lambda_0))

print("\nEffective indices:", neff)
print("\nGroup indices:", ng)

print(f"\nAt {wl[idx]*1000:.2f} nm:")
print(f"neff = {neff[idx]:.8f}")
print(f"ng = {ng[idx]:.8f}")


# SAVE RESULTS

np.savez(
    "tidy3d_variable_grid.npz",
    wavelength_um=wl,
    neff=neff,
    ng=ng,
)


# PLOTS

fig, axs = plt.subplots(1, 2, figsize=(13, 5))

axs[0].plot(wl*1000, neff, "o-", markersize=3)
axs[0].set_xlabel("Wavelength (nm)")
axs[0].set_ylabel("Effective index")
axs[0].set_title("Effective index - Variable grid")
axs[0].grid(True)

axs[1].plot(wl*1000, ng, "o-", markersize=3)
axs[1].set_xlabel("Wavelength (nm)")
axs[1].set_ylabel("Group index")
axs[1].set_title("Group index - Variable grid")
axs[1].grid(True)

plt.suptitle("Tidy3D - Wavelength-dependent automatic grid")

plt.tight_layout()
plt.show()