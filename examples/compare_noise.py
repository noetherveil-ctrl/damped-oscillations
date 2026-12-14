import numpy as np

from oscfit import fit_signal


if __name__ == "__main__":
    time = np.linspace(0, 20, 401)
    clean = 0.3 + 2.0 * np.exp(-0.15 * time) * np.cos(2 * np.pi * 0.8 * time + 0.4)
    noise = np.random.default_rng(42).standard_normal(time.size)

    print("Шум    Период, с    Затухание, 1/с    RMSE")
    for level in (0.0, 0.05, 0.20):
        fit = fit_signal(time, clean + level * noise)
        print(f"{level:4.2f}   {fit.period_s:9.5f}    {fit.damping_per_s:14.5f}    {fit.rmse:.5f}")
