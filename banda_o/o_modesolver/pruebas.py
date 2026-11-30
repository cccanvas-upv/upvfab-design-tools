import inspect
from upvfab_design_tools.modesolver import Tidy3DModeSolver

conversion_function = Tidy3DModeSolver.solve.__globals__[
    "cross_section_to_tidy3d_simulation"
]

print("\n--- MATERIAL TO TIDY3D MEDIUM ---\n")

print(inspect.getsource(
    conversion_function.__globals__["material_to_tidy3d_medium"]
))

print("\n--- GEOMETRY TO TIDY3D STRUCTURE ---\n")

print(inspect.getsource(
    conversion_function.__globals__["geometry_to_tidy3d_structure"]
))