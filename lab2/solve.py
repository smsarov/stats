"""Две модели совмещения прямоугольников по § 8.1."""

from itertools import product
from math import atan2, degrees, hypot, inf
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent


def jk(first, second):
    a, b = first
    c, d = second
    return (min(b, d) - max(a, c)) / (max(b, d) - min(a, c))


def vector(source, target):
    return tuple(jk(u, v) for u, v in zip(source, target))


def transform(box, scale=1, shift=(0, 0)):
    return tuple((scale * a + h, scale * b + h) for (a, b), h in zip(box, shift))


def center_shift(source, target):
    return tuple((sum(v) - sum(u)) / 2 for u, v in zip(source, target))


def scale_range(source, target, level):
    """Пересечение линейных ограничений JK >= level по обеим осям."""
    lo, hi = 0.0, inf
    for (a, b), (c, d) in zip(source, target):
        # Каждая граница записывается как slope * k + offset.
        upper = [(b, 0), (0, d)]
        lower = [(a, 0), (0, c)]
        widths = [(u - l, v - w) for (u, v), (l, w) in product(upper, lower)]
        for (m, n), (p, q) in product(widths, repeat=2):
            # m*k+n >= level*(p*k+q)
            slope = m - level * p
            rhs = level * q - n
            if slope > 0:
                lo = max(lo, rhs / slope)
            elif slope < 0:
                hi = min(hi, rhs / slope)
            elif rhs > 0:
                return None

    return (lo, hi) if hi >= lo and hi > 0 else None


def best_scale(source, target):
    # В обоих примерах существуют положительные масштабы с перекрытием.
    if scale_range(source, target, 0) is None:
        return None

    low, high = 0.0, 1.0
    for _ in range(55):
        mid = (low + high) / 2
        if scale_range(source, target, mid) is None:
            high = mid
        else:
            low = mid
    return scale_range(source, target, low)[1]


def polar(box):
    """Радиус и непрерывный диапазон углов для прямоугольника вне начала координат."""
    corners = list(product(*box))
    near = [max(a, -b, 0) for a, b in box]
    radii = hypot(*near), max(hypot(x, y) for x, y in corners)
    if radii[0] == 0:
        raise ValueError(
            "Для угловой проекции выберите прямоугольник вне начала координат"
        )

    angles = sorted(degrees(atan2(y, x)) for x, y in corners)
    gaps = [b - a for a, b in zip(angles, angles[1:] + [angles[0] + 360])]
    i = gaps.index(max(gaps))
    return radii, (angles[(i + 1) % 4], angles[i] + (360 if i < 3 else 0))


def draw(ax, source, target, label):
    for box, color, name in [(target, "#326594", "B"), (source, "#ce641b", "Q")]:
        (a, b), (c, d) = box
        ax.add_patch(
            Rectangle(
                (a, c),
                b - a,
                d - c,
                facecolor=color + "30",
                edgecolor=color,
                linewidth=1.8,
            )
        )
        ax.text(
            (a + b) / 2,
            (c + d) / 2,
            name,
            ha="center",
            va="center",
            color=color,
            weight="bold",
        )

    ax.axhline(0, color="0.35", lw=0.9)
    ax.axvline(0, color="0.35", lw=0.9)
    ax.set_aspect("equal")
    ax.set(xlabel="x", ylabel="y", title=label)
    ax.update_datalim([(0, 0)])
    ax.margins(0.06)
    from matplotlib.ticker import MaxNLocator

    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.set_axisbelow(True)
    ax.grid(alpha=0.22)


def main():
    cases = [
        (((1, 3), (2, 4)), ((1, 5), (1, 5))),
        (((1, 3), (1, 3)), ((4, 12), (4, 12))),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    rows = []

    for label, ax, (source, target) in zip(("а", "б"), axes, cases):
        draw(ax, source, target, f"({label})")
        shift = center_shift(source, target)
        scale = best_scale(source, target)
        print(
            label, "сдвиг", shift, "допустимые масштабы", scale_range(source, target, 0)
        )
        if label == "б":
            print("Полярные проекции", polar(source), polar(target))

        for name, box in [
            ("Исходное положение", source),
            ("Сдвиг", transform(source, shift=shift)),
            ("Масштабирование", transform(source, scale=scale)),
        ]:
            x, y = vector(box, target)
            rows.append(
                f"{label} & {name} & {x:.4f} & {y:.4f} & {min(x, y):.4f}" + r" \\"
            )
        print("Оптимальный масштаб", scale)

    (ROOT / "models.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    fig.savefig(ROOT / "objects.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
