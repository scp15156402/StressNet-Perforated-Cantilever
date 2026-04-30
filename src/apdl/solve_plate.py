import numpy as np
from ansys.mapdl.core import launch_mapdl


def get_mapdl_instance():
    """
    Launch a persistent MAPDL instance to be reused across samples.
    Call once at the start of build_dataset, pass instance to solve_plate.
    """
    return launch_mapdl()


def solve_plate(mapdl, W, H, holes):
    """
    Solves one plate geometry using an existing MAPDL instance.
    Clears and resets state between samples — no launch/exit overhead.
    """
    mapdl.clear()
    mapdl.prep7()

    # --- Element ---
    mapdl.et(1, "PLANE182")
    mapdl.keyopt(1, 3, 2)  # plane stress

    # --- Material ---
    mapdl.mp("EX",   1, 210e9)
    mapdl.mp("PRXY", 1, 0.3)

    mapdl.r(1, 1)
    mapdl.mat(1)
    mapdl.type(1)
    mapdl.real(1)

    # --- Geometry ---
    plate = mapdl.blc4(0, 0, W, H)

    for (xi, yi, r) in holes:
        hole  = mapdl.cyl4(xi, yi, r)
        plate = mapdl.asba(plate, hole)

    # --- Mesh ---
    mapdl.esize(min(W, H) / 100)
    mapdl.amesh("ALL")

    # --- BCs ---
    # Bottom edge fixed
    mapdl.nsel("S", "LOC", "Y", 0)
    mapdl.d("ALL", "UX", 0)
    mapdl.d("ALL", "UY", 0)

    # Top edge: uniform distributed load in Y
    mapdl.nsel("S", "LOC", "Y", H)
    mapdl.f("ALL", "FY", 1e6)

    # Left and right edges: free
    mapdl.allsel()

    # --- Solve ---
    mapdl.run("/SOLU")
    mapdl.solve()
    mapdl.finish()

    # --- Post ---
    mapdl.post1()

    nodes = mapdl.mesh.nodes[:, :2]

    sx  = mapdl.post_processing.nodal_component_stress("X")
    sy  = mapdl.post_processing.nodal_component_stress("Y")
    txy = mapdl.post_processing.nodal_component_stress("XY")

    stress = np.vstack([sx, sy, txy]).T

    return nodes, stress