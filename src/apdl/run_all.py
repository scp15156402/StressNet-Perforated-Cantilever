#run_all.py
import numpy as np
from src.geometry.generate_geometry import generate_geometry
from src.apdl.dispatcher import solve_geometry


def sample_multi_hole_count(mu=4, sigma=1.5):
    while True:
        n = int(np.round(np.random.normal(mu, sigma)))
        if 4 <= n <= 8:
            return n


def run_batch():
    class_schedule = [
        (0,    500),
        (1,   2000),
        (2,   2000),
        (3,   2000),
        ("multi", 4500),
    ]

    results = []
    global_idx = 0

    for class_id, count in class_schedule:
        for i in range(count):

            N_holes = sample_multi_hole_count() if class_id == "multi" else class_id

            geom = generate_geometry(N_holes=N_holes)

            uid = f"{N_holes}_{global_idx:05d}_0"
            geom["uid"] = uid

            nodes, stress = solve_geometry(geom)
            results.append((geom, nodes, stress))

            global_idx += 1

    return results