from src.apdl.solve_plate import solve_plate


def solve_geometry(mapdl, geometry):
    """
    Routes geometry to solve_plate.
    mapdl instance is passed in from build_dataset — not launched here.
    """
    W     = geometry["W"]
    H     = geometry["H"]
    holes = geometry["holes"]

    return solve_plate(mapdl, W, H, holes)