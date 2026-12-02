
# 4 MODES TARDA PROU
#importem tot lo necessari: cross_sections, materials, solvers, ferramentes de plot
import numpy as np
import matplotlib.pyplot as plt
from upvfab_design_tools.core.cross_section import CrossSection
from upvfab_design_tools.core.geometry import Rectangle, Trapezoid
from upvfab_design_tools.core.materials import (
    AIR,
    BCB,
    SILICON_NITRIDE_O_BAND,
    SILICON_NITRIDE,
    THERMAL_SILICON_DIOXIDE_O_BAND,
    THERMAL_SILICON_DIOXIDE,
)
from upvfab_design_tools.modesolver import FemwellModeSolver, Tidy3DModeSolver
from upvfab_design_tools.modesolver import plot_modes_grid
from upvfab_design_tools.core.visualization import (
    plot_cross_section,
    save_figure,
)
from upvfab_design_tools.core.waveguides import strip_waveguide, strip_waveguide_bcb


xs = strip_waveguide(
    width = 0.9, 
    height = 0.3,
    core_material = SILICON_NITRIDE_O_BAND,
    background_material= THERMAL_SILICON_DIOXIDE_O_BAND, 
    name = "strip_waveguide-o-band"
)

fig, ax = plot_cross_section(
    xs,
    wavelength_um = 1.31,
    show_names = True,
    show_indices = True,
)

# solver configuration

###############################################################################################################################################################################################
################################################################################################# femwell ############################################################################
#################################################################################################################################################################################################


solver = FemwellModeSolver(
    default_resolution=0.3, #default mesh resolution in um
    min_resolution=0.03, #minimum automatically generated resolution in um
    resolution_factor=6.0, #automatic resolution is approximately min_feature / resolution_factor
    filter_guided=True,#if True, only keeps modes with n_eff above the reference material
    reference_material=THERMAL_SILICON_DIOXIDE_O_BAND, #if None, xs background material is used
    guided_tolerance=1e-2, #minimum index difference for guided mode filtering
    enable_plots=False, #if True, plot mesh, domains and epsilon
)

wl = np.linspace(1.29, 1.32, 101)

neff_femwell = []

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

    if not te_modes:
        raise RuntimeError(
            f"No TE mode found at {wavelength:.6f} um"
        )

    mode = max(te_modes, key=lambda m: np.real(m.neff))

    neff_value = float(np.real(mode.neff))
    neff_femwell.append(neff_value)

    print(
        f"[{i+1}/{len(wl)}] "
        f"Wavelength = {wavelength*1000:.2f} nm | "
        f"neff = {neff_value:.8f}",
        flush=True,
    )

neff_femwell = np.array(neff_femwell)


# GROUP INDEX

ng_femwell = neff_femwell - wl * np.gradient(
    neff_femwell, wl, edge_order=2
)


# RESULTS AT 1310 nm

idx = np.argmin(np.abs(wl - 1.31))

print("\n--- FEMWELL RESULTS ---")

print("Effective indices:", neff_femwell)
print("Group indices:", ng_femwell)

print(f"\nAt {wl[idx]*1000:.2f} nm:")
print(f"neff = {neff_femwell[idx]:.8f}")
print(f"ng = {ng_femwell[idx]:.8f}")


# SAVE RESULTS

np.savez(
    "femwell_indices_o_band.npz",
    wavelength_um=wl,
    neff=neff_femwell,
    ng=ng_femwell,
)


# PLOTS

fig, axs = plt.subplots(1, 2, figsize=(12, 4))

axs[0].plot(
    wl*1000, neff_femwell, "o-",
    label="Femwell",
)

axs[0].set_xlabel("Wavelength (nm)")
axs[0].set_ylabel("Effective index")
axs[0].set_title("Effective index vs wavelength")
axs[0].legend()
axs[0].grid(True)

axs[1].plot(
    wl*1000, ng_femwell, "o-",
    label="Femwell",
)

axs[1].set_xlabel("Wavelength (nm)")
axs[1].set_ylabel("Group index")
axs[1].set_title("Group index vs wavelength")
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()

###################################################################################################################################################################################
################################################################################# TIDY ##########################################################################################
##########################################################################################################################################################################################



# # PARAMETERS

# lambda_0 = 1.31
# wl = np.linspace(1.29, 1.32, 101)


# # CROSS SECTION

# xs = strip_waveguide(
#     width=0.9,
#     height=0.3,
#     core_material=SILICON_NITRIDE_O_BAND,
#     background_material=THERMAL_SILICON_DIOXIDE_O_BAND,
#     name="strip_waveguide-o-band",
# )


# # MODE SOLVER

# solver = Tidy3DModeSolver(
#     min_steps_per_wvl=45,
#     reference_material=THERMAL_SILICON_DIOXIDE_O_BAND,
#     filter_guided=True,
#     guided_tolerance=1e-2,
#     group_index_step=False,
#     reference_wavelength_um=lambda_0,
# )


# # WAVELENGTH SWEEP

# neff = []

# for i, wavelength in enumerate(wl):

#     result = solver.solve(
#         cross_section=xs,
#         wavelength_um=float(wavelength),
#         num_modes=1,
#     )

#     te_modes = [
#         mode for mode in result.modes
#         if mode.te_fraction > 0.5
#     ]

#     mode = max(te_modes, key=lambda m: np.real(m.neff))

#     neff.append(np.real(mode.neff))

#     print(
#         f"[{i+1}/{len(wl)}] "
#         f"Lambda = {wavelength*1000:.2f} nm | "
#         f"neff = {neff[-1]:.8f}",
#         flush=True,
#     )

# neff = np.array(neff)


# # GROUP INDEX

# ng = neff - wl * np.gradient(neff, wl, edge_order=2)


# # RESULTS

# idx = np.argmin(np.abs(wl - lambda_0))

# print("\nEffective indices:", neff)
# print("\nGroup indices:", ng)

# print(f"\nAt {wl[idx]*1000:.2f} nm:")
# print(f"neff = {neff[idx]:.8f}")
# print(f"ng = {ng[idx]:.8f}")


# # SAVE RESULTS

# np.savez(
#     "tidy3d_variable_grid.npz",
#     wavelength_um=wl,
#     neff=neff,
#     ng=ng,
# )


# # PLOTS

# fig, axs = plt.subplots(1, 2, figsize=(13, 5))

# axs[0].plot(wl*1000, neff, "o-", markersize=3)
# axs[0].set_xlabel("Wavelength (nm)")
# axs[0].set_ylabel("Effective index")
# axs[0].set_title("Effective index - Variable grid")
# axs[0].grid(True)

# axs[1].plot(wl*1000, ng, "o-", markersize=3)
# axs[1].set_xlabel("Wavelength (nm)")
# axs[1].set_ylabel("Group index")
# axs[1].set_title("Group index - Variable grid")
# axs[1].grid(True)

# plt.suptitle("Tidy3D - Wavelength-dependent automatic grid")

# plt.tight_layout()
# plt.show()