from pathlib import Path

import numpy as np


if __name__ == "__main__":
    time = np.linspace(0, 20, 401)
    random = np.random.default_rng(42)
    signal = 0.3 + 2.0 * np.exp(-0.15 * time) * np.cos(2 * np.pi * 0.8 * time + 0.4)
    signal += random.normal(0, 0.05, time.size)
    np.savetxt(Path(__file__).with_name("demo.csv"), np.column_stack((time, signal)),
               delimiter=",", header="time_s,displacement", comments="", fmt="%.9g")
