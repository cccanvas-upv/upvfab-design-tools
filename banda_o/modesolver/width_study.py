import numpy as np
import matplotlib.pyplot as plt

from time import perf_counter

from upvfab_design_tools.core.materials import (
    SILICON_NITRIDE,
    THERMAL_SILICON_DIOXIDE,
    SILICON_NITRIDE_O_BAND,
    THERMAL_SILICON_DIOXIDE_O_BAND,
)

from upvfab_design_tools.core.waveguides import (
    strip_waveguide,
)

from upvfab_design_tools.modesolver import (
    FemwellModeSolver,
    Tidy3DModeSolver,
)


# ============================================================
# PARAMETERS
# ============================================================

backend = "femwell"  # "tidy3d", "femwell" or "both"

wavelength = 1.55
height = 0.3

widths = np.linspace(0.2, 1.6, 57)

num_modes = 10

guided_tolerance = 0
core_material = SILICON_NITRIDE_O_BAND
background_material = THERMAL_SILICON_DIOXIDE_O_BAND

n_cladding = float(
    np.real(background_material.n(wavelength))
)


# ============================================================
# SOLVER CONFIGURATION
# ============================================================

solvers = {}

if backend in ("tidy3d", "both"):

    solvers["Tidy3D"] = Tidy3DModeSolver(
        min_steps_per_wvl=45,
        reference_material=background_material,
        filter_guided=True,
        guided_tolerance=guided_tolerance,
        group_index_step=False,
    )


if backend in ("femwell", "both"):

    solvers["Femwell"] = FemwellModeSolver(
        default_resolution=0.3,
        min_resolution=0.03,
        resolution_factor=6.0,
        reference_material=background_material,
        filter_guided=True,
        guided_tolerance=guided_tolerance,
        enable_plots=False,
    )


if not solvers:
    raise ValueError(f"Unknown backend: {backend}")


# ============================================================
# WIDTH SWEEP
# ============================================================

results = {}

for solver_name, solver in solvers.items():

    print(f"\n--- {solver_name} ---")

    neff_te = np.full(
        (len(widths), num_modes), np.nan
    )

    neff_tm = np.full(
        (len(widths), num_modes), np.nan
    )

    count_te = np.zeros(len(widths), dtype=int)
    count_tm = np.zeros(len(widths), dtype=int)

    for i, width in enumerate(widths):

        start = perf_counter()

        xs = strip_waveguide(
            width=float(width),
            height=height,
            core_material=core_material,
            background_material=background_material,
            name="strip_waveguide-o-band",
        )

        result = solver.solve(
            cross_section=xs,
            wavelength_um=wavelength,
            num_modes=num_modes,
        )

        te_modes = []
        tm_modes = []

        for mode in result.modes:

            neff = float(np.real(mode.neff))

            if mode.te_fraction is None:
                raise RuntimeError(
                    "TE fraction not available."
                )

            if mode.te_fraction >= 0.5:
                te_modes.append(mode)

            else:
                tm_modes.append(mode)


        # Sort modes by decreasing effective index

        te_modes.sort(
            key=lambda m: np.real(m.neff),
            reverse=True,
        )

        tm_modes.sort(
            key=lambda m: np.real(m.neff),
            reverse=True,
        )


        # Store effective indices

        for j, mode in enumerate(te_modes):

            neff_te[i, j] = np.real(mode.neff)

        for j, mode in enumerate(tm_modes):

            neff_tm[i, j] = np.real(mode.neff)


        # Count guided modes

        count_te[i] = len(te_modes)
        count_tm[i] = len(tm_modes)


        print(
            f"[{i+1}/{len(widths)}] "
            f"Width = {width:.3f} um | "
            f"TE = {count_te[i]} | "
            f"TM = {count_tm[i]} | "
            f"Time = {perf_counter()-start:.2f} s",
            flush=True,
        )

        if len(result.modes) == num_modes:

            print(
                "Warning: requested mode limit reached.",
                flush=True,
            )


    results[solver_name] = {
        "neff_te": neff_te,
        "neff_tm": neff_tm,
        "count_te": count_te,
        "count_tm": count_tm,
    }


    # Save results

    np.savez(
        f"{solver_name.lower()}_width_sweep.npz",
        widths_um=widths,
        wavelength_um=wavelength,
        height_um=height,
        n_cladding=n_cladding,
        guided_tolerance=guided_tolerance,
        neff_te=neff_te,
        neff_tm=neff_tm,
        count_te=count_te,
        count_tm=count_tm,
    )


# ============================================================
# EFFECTIVE INDEX PLOTS
# ============================================================

fig, axs = plt.subplots(
    len(results),
    1,
    figsize=(10, 5 * len(results)),
    squeeze=False,
)

for ax, (solver_name, data) in zip(
    axs.flat, results.items()
):

    for j in range(num_modes):

        if np.any(np.isfinite(data["neff_te"][:, j])):

            ax.plot(
                widths,
                data["neff_te"][:, j],
                "o-",
                markersize=3,
                label=f"TE{j}",
            )

        if np.any(np.isfinite(data["neff_tm"][:, j])):

            ax.plot(
                widths,
                data["neff_tm"][:, j],
                "s--",
                markersize=3,
                label=f"TM{j}",
            )


    ax.axhline(
        n_cladding,
        color="black",
        linestyle=":",
        label="Cladding index",
    )

    ax.axhline(
        n_cladding + guided_tolerance,
        color="gray",
        linestyle="--",
        label="Guided mode threshold",
    )

    ax.set_xlabel("Waveguide width (um)")
    ax.set_ylabel("Effective index")

    ax.set_title(
        f"{solver_name} - Effective index vs width"
    )

    ax.grid(True)

    # SINGLE-MODE TE REGION

count_te = data["count_te"]

ax.fill_between(
    widths,
    0,
    1,
    where=(count_te == 1),
    transform=ax.get_xaxis_transform(),
    color="green",
    alpha=0.08,
    label="Single-mode TE region",
    step="mid",
)


# TE MULTIMODE THRESHOLD

multimode_idx = np.where(count_te >= 2)[0]

if len(multimode_idx) > 0:

    idx = multimode_idx[0]
    width_cutoff = widths[idx]

    ax.axvline(
        width_cutoff,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"TE1 onset: {width_cutoff:.3f} µm",
    )

    if idx > 0 and count_te[idx - 1] == 1:

        print(
            f"{solver_name}: "
            f"TE1 onset between "
            f"{widths[idx-1]:.3f} and "
            f"{widths[idx]:.3f} µm"
        )


    ax.legend()

plt.tight_layout()


# ============================================================
# NUMBER OF GUIDED MODES
# ============================================================

fig, axs = plt.subplots(
    len(results),
    1,
    figsize=(10, 4 * len(results)),
    squeeze=False,
)

for ax, (solver_name, data) in zip(
    axs.flat, results.items()
):

    ax.step(
        widths,
        data["count_te"],
        where="mid",
        label="TE modes",
    )

    ax.step(
        widths,
        data["count_tm"],
        where="mid",
        label="TM modes",
    )

    ax.step(
        widths,
        data["count_te"] + data["count_tm"],
        where="mid",
        linestyle="--",
        label="Total guided modes",
    )

    ax.set_xlabel("Waveguide width (um)")
    ax.set_ylabel("Number of guided modes")

    ax.set_title(
        f"{solver_name} - Number of guided modes"
    )

    ax.set_yticks(
        np.arange(
            0,
            np.max(
                data["count_te"] + data["count_tm"]
            ) + 1,
        )
    )

    ax.grid(True)
    ax.legend()

plt.tight_layout()


# ============================================================
# MODAL ANALYSIS
# ============================================================

for solver_name, data in results.items():

    print(f"\n--- {solver_name}: MODAL ANALYSIS ---")

    for pol in ("te", "tm"):

        indices = data[f"neff_{pol}"]

        for j in range(num_modes):

            valid = np.where(
                np.isfinite(indices[:, j])
            )[0]

            if len(valid) > 0:

                first = valid[0]

                if first == 0:

                    print(
                        f"{pol.upper()}{j}: "
                        f"guided from first sampled width "
                        f"({widths[first]:.3f} um)"
                    )

                else:

                    print(
                        f"{pol.upper()}{j}: "
                        f"onset between "
                        f"{widths[first-1]:.3f} and "
                        f"{widths[first]:.3f} um"
                    )


    single_te = widths[
        data["count_te"] == 1
    ]

    single_total = widths[
        data["count_te"] + data["count_tm"] == 1
    ]

    print("\nSingle TE mode sampled widths:")
    print(single_te)

    print("\nSingle guided mode sampled widths:")
    print(single_total)


plt.show()