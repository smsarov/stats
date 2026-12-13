"""Внутреннее и внешнее множества решений твинной регрессии."""

from itertools import product
from pathlib import Path

import numpy as np


def vertices(matrix, bounds):
    # Все сочетания концов двух интервалов правой части.
    corners = np.array(list(product(*bounds)))
    return np.linalg.solve(matrix, corners.T).T


def corridor(points, x):
    values = points @ [x, 1]
    return values.min(), values.max()


def solve(matrix, bounds):
    center = bounds.mean(axis=1)
    radius = np.diff(bounds, axis=1).ravel() / 2
    beta = np.linalg.solve(matrix, center)
    tol = np.min(radius - abs(matrix @ beta - center))
    points = vertices(matrix, bounds)
    print("Коэффициенты:", beta, "максимум Tol:", tol)
    for x in range(5):
        print(x, corridor(points, x))
    for x, interval in zip(matrix[:, 0], bounds):
        np.testing.assert_allclose(corridor(points, x), interval)
    return points


def main():
    matrix = np.array([[1, 1], [3, 1]])
    inner = np.array([[4, 6], [10, 12]])
    outer = np.array([[3, 7], [9, 13]])
    rows = []
    for index, bounds in enumerate((inner, outer), 1):
        points = solve(matrix, bounds)
        cells = [f"({a:g},{b:g})" for a, b in points]
        rows.append(rf"\Omega_{index} & " + " & ".join(cells) + r" \\")
    Path(__file__).with_name("vertices.tex").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
