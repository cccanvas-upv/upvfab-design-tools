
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
    width = 1, 
    height = 0.3,
    core_material = SILICON_NITRIDE,
    background_material= THERMAL_SILICON_DIOXIDE, 
    name = "strip_waveguide-o-band"
)

fig, ax = plot_cross_section(
    xs,
    wavelength_um = 1.55,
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
    reference_material=THERMAL_SILICON_DIOXIDE, #if None, xs background material is used
    guided_tolerance=1e-2, #minimum index difference for guided mode filtering
    enable_plots=False, #if True, plot mesh, domains and epsilon
)

wl = np.linspace(1.5, 1.6, 101)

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



# solver = Tidy3DModeSolver(
#     min_steps_per_wvl = 45, 
#     reference_material = THERMAL_SILICON_DIOXIDE_O_BAND, 
#     filter_guided = True, 
#     guided_tolerance = 1e-2, 
#     group_index_step= True
# )


# import tidy3d as td

# wl = np.linspace(1.29, 1.32, 61)

# # Build the reference mode solver at 1310 nm
# result = solver.solve(
#     cross_section=xs,
#     wavelength_um=1.31,
#     num_modes=1,
# )

# mode_solver = result.metadata["mode_solver"]

# # Frequency sweep
# freqs = td.C_0 / wl

# mode_solver_sweep = mode_solver.copy(
#     update={"freqs": tuple(freqs)}
# )

# # Solve all frequencies using the same simulation
# mode_data = mode_solver_sweep.solve()

# # Extract results
# wl = td.C_0 / mode_data.n_eff.coords["f"].values

# neff = mode_data.n_eff.sel(mode_index=0).values
# ng = mode_data.n_group.sel(mode_index=0).values

# # Sort by increasing wavelength
# order = np.argsort(wl)

# wl = wl[order]
# neff = neff[order]
# ng = ng[order]

# # Numerical derivative for comparison
# ng_gradient = neff - wl * np.gradient(
#     neff, wl, edge_order=2
# )

# ng_error = np.abs(ng - ng_gradient)

#PRUEBA ANTERIOR A HOY

# wl = np.linspace(1.29, 1.32, 60)
# neff = []

# for wavelength in wl:
#     result = solver.solve(
#         cross_section=xs, 
#         wavelength_um=float(wavelength), 
#         num_modes = 1,
#     )

#     te_modes = [mode for mode in result.modes if mode.te_fraction>0.5]
#     mode = max(te_modes, key=lambda m: np.real(m.neff))
#     neff.append(np.real(mode.neff))

# neff = np.array(neff)
# ng = neff - wl * np.gradient(neff, wl, edge_order=2)

# print("Effective indices:", neff)
# print("Group indices:", ng)

# # Group index at 1310 nm
# idx = np.argmin(np.abs(wl - 1.31))

# print(f"\nAt {wl[idx]*1000:.1f} nm:")
# print(f"neff = {neff[idx]:.8f}")
# print(f"ng = {ng[idx]:.8f}")

# fig, axs = plt.subplots(1, 2, figsize=(12, 4))

# axs[0].plot(wl * 1000, neff, "o-")
# axs[0].set_xlabel("Wavelength (nm)")
# axs[0].set_ylabel("Effective index")
# axs[0].set_title("Effective index vs wavelength")
# axs[0].grid(True)

# axs[1].plot(wl * 1000, ng, "o-")
# axs[1].set_xlabel("Wavelength (nm)")
# axs[1].set_ylabel("Group index")
# axs[1].set_title("Group index vs wavelength")
# axs[1].grid(True)

# plt.tight_layout()
# plt.show()

# import tidy3d as td

# from time import perf_counter
# from tidy3d.plugins.mode import ModeSolver


# # SIMULATION PARAMETERS

# # lambda_0 = 1.31
# # wl = np.linspace(1.29, 1.32, 61)

# lambda_0 = 1.55
# wl = np.linspace(1.5, 1.6, 101)

# min_steps_per_wvl = 45



# # GET CONVERSION FUNCTIONS FROM OUR LIBRARY

# backend_globals = Tidy3DModeSolver.solve.__globals__

# build_simulation = backend_globals[
#     "cross_section_to_tidy3d_simulation"
# ]

# build_plane = backend_globals["mode_solver_plane"]


# # REFERENCE SIMULATION AT 1310 nm

# sim_ref = build_simulation(
#     xs,
#     wavelength_um=lambda_0,
#     min_steps_per_wvl=min_steps_per_wvl,
# )

# plane = build_plane(xs)


# # EXTRACT REFERENCE GRID

# grid_ref = sim_ref.grid.boundaries

# grid_coordinates = {}

# for axis, axis_name in enumerate(("x", "y", "z")):

#     coords = np.asarray(getattr(grid_ref, axis_name))

#     lower = sim_ref.bounds[0][axis]
#     upper = sim_ref.bounds[1][axis]

#     # Exclude PML cells from custom grid definition
#     mask = (
#         (coords >= lower - 1e-9)
#         & (coords <= upper + 1e-9)
#     )

#     grid_coordinates[axis_name] = coords[mask]


# # CREATE FIXED GRID

# fixed_grid = td.GridSpec(
#     grid_x=td.CustomGridBoundaries(
#         coords=grid_coordinates["x"]
#     ),
#     grid_y=td.CustomGridBoundaries(
#         coords=grid_coordinates["y"]
#     ),
#     grid_z=td.CustomGridBoundaries(
#         coords=grid_coordinates["z"]
#     ),
#     wavelength=lambda_0,
# )


# # MODE SPECIFICATION

# mode_spec = td.ModeSpec(
#     num_modes=1,
#     precision="double",
#     target_neff=float(np.real(SILICON_NITRIDE.n(lambda_0))),
#     group_index_step=False,
# )


# # WAVELENGTH SWEEP

# neff = []

# for i, wavelength in enumerate(wl):

#     print(
#         f"\n[{i+1}/{len(wl)}] "
#         f"Wavelength = {wavelength*1000:.2f} nm",
#         flush=True,
#     )

#     start = perf_counter()

#     # Build simulation with updated material permittivities

#     sim = build_simulation(
#         xs,
#         wavelength_um=float(wavelength),
#         min_steps_per_wvl=min_steps_per_wvl,
#     )

#     # Replace automatic grid with fixed grid

#     sim = sim.copy(
#         update={"grid_spec": fixed_grid}
#     )

#     # Verify that the actual grid is unchanged

#     for axis_name in ("x", "y", "z"):

#         current_coords = np.asarray(
#             getattr(sim.grid.boundaries, axis_name)
#         )

#         reference_coords = np.asarray(
#             getattr(grid_ref, axis_name)
#         )

#         np.testing.assert_allclose(
#             current_coords,
#             reference_coords,
#             rtol=0,
#             atol=1e-9,
#         )

#     print("Fixed grid verified.", flush=True)

#     print(
#         f"n_SiN = "
#         f"{SILICON_NITRIDE.n(wavelength):.8f}"
#     )

#     print(
#         f"n_SiO2 = "
#         f"{THERMAL_SILICON_DIOXIDE.n(wavelength):.8f}"
#     )

#     print("Solving mode...", flush=True)

#     mode_solver = ModeSolver(
#         simulation=sim,
#         plane=plane,
#         mode_spec=mode_spec,
#         freqs=[td.C_0 / wavelength],
#     )

#     mode_data = mode_solver.solve()

#     neff_value = float(
#         np.real(mode_data.n_eff.values.item())
#     )

#     neff.append(neff_value)

#     print(f"neff = {neff_value:.10f}")
#     print(f"Elapsed time = {perf_counter()-start:.2f} s")


# neff = np.array(neff)


# # GROUP INDEX

# dneff_dwl = np.gradient(
#     neff,
#     wl,
#     edge_order=2,
# )

# ng = neff - wl * dneff_dwl


# # RESULTS AT CENTRAL WAVELENGTH

# idx = np.argmin(np.abs(wl - lambda_0))

# print("\n--- FINAL RESULTS ---")

# print("Wavelengths (nm):", wl * 1000)
# print("Effective indices:", neff)
# print("Group indices:", ng)

# print(f"\nAt {wl[idx]*1000:.2f} nm:")

# print(f"neff = {neff[idx]:.10f}")
# print(f"ng = {ng[idx]:.10f}")

# print(
#     f"dneff/dlambda = "
#     f"{dneff_dwl[idx]:.10f} um^-1"
# )


# # SAVE RESULTS

# np.savez(
#     "tidy3d_fixed_grid_dispersive.npz",
#     wavelength_um=wl,
#     neff=neff,
#     ng=ng,
#     dneff_dwl=dneff_dwl,
# )


# # PLOTS

# fig, axs = plt.subplots(1, 2, figsize=(12, 4))

# axs[0].plot(
#     wl * 1000,
#     neff,
#     "o-",
#     markersize=3,
#     label="Tidy3D ",
# )

# axs[0].set_xlabel("Wavelength (nm)")
# axs[0].set_ylabel("Effective index")
# axs[0].set_title("Effective index vs wavelength")
# axs[0].grid(True)
# axs[0].legend()


# axs[1].plot(
#     wl * 1000,
#     ng,
#     "o-",
#     markersize=3,
#     label="Tidy3D ",
# )

# axs[1].set_xlabel("Wavelength (nm)")
# axs[1].set_ylabel("Group index")
# axs[1].set_title("Group index vs wavelength")
# axs[1].grid(True)
# axs[1].legend()

# plt.show()




    