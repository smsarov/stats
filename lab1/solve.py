from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import correlate, find_peaks
from scipy.stats import chi2

base = Path(__file__).resolve().parent
dt = 0.02
w = 2 * np.pi


def estimate(z, period):
    x = np.arange(len(z)) * dt
    M = np.column_stack(
        (np.sin(w * x / period), np.cos(w * x / period), np.ones(len(z)))
    )
    a, b, c = np.linalg.lstsq(M, z, rcond=None)[0]
    return np.array([period, np.hypot(a, b), np.arctan2(b, a), c])


def crossing_period(u):
    i = np.where((u[:-1] <= 0) & (u[1:] > 0))[0]
    roots = i + u[i] / (u[i] - u[i + 1])
    return dt * (roots[-1] - roots[0]) / (len(i) - 1)


def acf_period(u, count):
    r = correlate(u, u)[len(u) - 1 :] / np.arange(len(u), 0, -1)
    peak = find_peaks(r[: len(u) // 2])[0][count - 1]

    a, b, c = r[peak - 1 : peak + 2]
    shift = 0.5 * (a - c) / (a - 2 * b + c)
    return dt * (peak + shift) / count


def time_methods(z, filtered=None):
    u = z - z.mean() if filtered is None else filtered
    count = 100 if len(z) > 1000 else 1
    periods = crossing_period(u), acf_period(u, count)
    return np.array([estimate(z, period) for period in periods])


def band(z, T):
    f = np.fft.rfftfreq(len(z), dt)
    return np.fft.irfft(np.fft.rfft(z) * (abs(f - 1 / T) <= 0.6))


def plot_record(t, y, means, v, ref):
    fig, axs = plt.subplots(2, 1, figsize=(8, 4.4), layout="constrained")
    axs[0].plot(t.reshape(-1, 1000).mean(1), means, ".-")
    axs[0].set(xlabel="Время, мкс", ylabel="Среднее, мВ")

    axs[1].plot(t[:100], y[:100], ".", color="0.55", label="Измерения")
    axs[1].plot(t[:100], v[:100] + ref[3], label="Выделенная гармоника")
    axs[1].set(xlabel="Время, мкс", ylabel="Напряжение, мВ")
    axs[1].legend(ncol=2, fontsize=8)

    (base / "figures").mkdir(exist_ok=True)
    fig.savefig(base / "figures/signal.png", dpi=300)
    plt.close(fig)


def noise_sweep(signal, noise, ref, grids):
    with open(base / "errors.tex", "w") as out:
        for j in range(1, 11):
            for n in (100, 1000):
                blocks = (
                    ref[3]
                    + signal[:n]
                    + noise.reshape(-1, n) * j * ref[1] / noise.std()
                )
                frequencies = chi_frequencies(blocks, grids[n], j * ref[1])
                errors = []
                for z, f in zip(blocks, frequencies):
                    filtered = band(z, ref[0])
                    d = np.vstack((time_methods(z, filtered), estimate(z, 1 / f))) - ref
                    d[:, 2] = np.angle(np.exp(1j * d[:, 2]))
                    errors.append(abs(d))
                row = np.median(errors, axis=0).flatten()
                print(
                    str(n)
                    + " & 1/"
                    + str(j)
                    + " & "
                    + " & ".join("%.3f" % a for a in row)
                    + r" \\",
                    file=out,
                )


def design(n, f):
    angle = w * f * np.arange(n) * dt
    return np.column_stack((np.sin(angle), np.cos(angle), np.ones(n)))


def profile_grid(n, f0):
    """Базисы для многократной обработки блоков на одной сетке."""
    frequencies = np.linspace(f0 - 0.6, f0 + 0.6, 241)
    bases = np.array([np.linalg.qr(design(n, f))[0].T for f in frequencies])
    return frequencies, bases


def chi_frequencies(blocks, grid, sigma):
    frequencies, bases = grid

    # Энергия остатка равна разности энергий данных и их проекции.
    coefficients = blocks @ bases.reshape(-1, blocks.shape[1]).T
    energy = np.sum(coefficients.reshape(len(blocks), -1, 3) ** 2, axis=2)
    profile = (np.sum(blocks**2, axis=1, keepdims=True) - energy) / sigma**2
    return frequencies[profile.argmin(axis=1)]


def full_profile(y, f0, sigma):
    """Локальный минимум χ² и профильный интервал периода."""

    def objective(f):
        matrix = design(len(y), f)
        coef = np.linalg.lstsq(matrix, y, rcond=None)[0]
        return np.sum((y - matrix @ coef) ** 2) / sigma**2

    step = 1 / (len(y) * dt)
    lo, hi = f0 - step / 2, f0 + step / 2
    result = minimize_scalar(
        objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-11}
    )
    level = result.fun + chi2.ppf(0.95, 1)
    lower = brentq(lambda f: objective(f) - level, lo, result.x)
    upper = brentq(lambda f: objective(f) - level, result.x, hi)
    print("χ²:", result.fun, "интервал T:", 1 / upper, 1 / lower)
    return estimate(y, 1 / result.x)


def measurements(y, T, v, sigma, grids):
    rows = []

    def add(n, mode, method, values):
        cells = [str(n), mode, method] + [
            "$" + format(value, ".8f" if i == 0 else ".3f") + "$"
            for i, value in enumerate(values)
        ]
        rows.append(" & ".join(cells) + r" \\")

    for n in (100, 1000, len(y)):
        z = y[:n]
        if n in grids:
            for name, values in zip(("нули", "АКФ"), time_methods(z)):
                add(n, "нет", name, values)
            filtered = band(z, T)
            f = chi_frequencies(z[None, :], grids[n], sigma)[0]
            best = estimate(z, 1 / f)
        else:
            filtered = v
            best = full_profile(y, 1 / T, sigma)

        for name, values in zip(("нули", "АКФ"), time_methods(z, filtered)):
            add(n, "да", name, values)
        add(n, "нет", r"$\chi^2$", best)

    (base / "measurements.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    t, y = np.loadtxt(base / "data.csv", delimiter=",", skiprows=1).T
    np.testing.assert_allclose(np.diff(t), dt)

    means = y.reshape(-1, 1000).mean(1)
    u = y - np.repeat(means, 1000)
    F = np.fft.rfft(u)
    k = np.argmax(abs(F))
    print(
        "Спектральный отсчёт и средние уровни:", k, means[:29].mean(), means[30:].mean()
    )

    G = np.zeros_like(F)
    G[k - 1 : k + 2] = F[k - 1 : k + 2]
    v = np.fft.irfft(G)

    T = len(t) * dt / k
    ref = estimate(y, T)
    print("Опорная модель:", ref)
    signal = ref[1] * np.sin(w * t / T + ref[2])
    noise = y - ref[3] - signal
    print("СКО остатка и отношение сигнал/шум:", noise.std(), ref[1] / noise.std())

    grids = {n: profile_grid(n, 1 / T) for n in (100, 1000)}
    measurements(y, T, v, noise.std(), grids)
    noise_sweep(signal, noise, ref, grids)
    plot_record(t, y, means, v, ref)


if __name__ == "__main__":
    main()
