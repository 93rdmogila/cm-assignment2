import numpy as np
import csv

TOL = 1e-6
MAX_SWEEPS = 100
OMEGA = 1.1

# Assignment 2 systems: variables must stay in the given order.
SYSTEMS = {
    "P1": (
        np.array([[1, 1, 1],
                  [2, -3, 4],
                  [3, 4, 5]], dtype=float),
        np.array([9, 13, 40], dtype=float)
    ),
    "P2": (
        np.array([[10, 1, 1],
                  [2, 10, 1],
                  [2, 2, 10]], dtype=float),
        np.array([12, 13, 14], dtype=float)
    ),
    "P3": (
        np.array([[5, 1, 1, 1],
                  [1, 7, 1, 1],
                  [1, 1, 6, 1],
                  [1, 1, 1, 4]], dtype=float),
        np.array([4, 12, -5, -6], dtype=float)
    )
}


def residual_inf(A, b, x):
    """Infinity norm of b - A*x."""
    return float(np.linalg.norm(b - A @ x, ord=np.inf))


def jacobi(A, b, tol=TOL, max_iter=MAX_SWEEPS):
    n = len(b)
    x = np.zeros(n)

    for sweep in range(1, max_iter + 1):
        x_new = np.zeros(n)

        # Every component uses ONLY values from the previous sweep.
        for i in range(n):
            total = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - total) / A[i, i]

        r = residual_inf(A, b, x_new)
        x = x_new.copy()

        if r < tol:
            return x, r, sweep, "converged"

    return x, r, max_iter, "max_iter"


def gauss_seidel(A, b, tol=TOL, max_iter=MAX_SWEEPS):
    n = len(b)
    x = np.zeros(n)

    for sweep in range(1, max_iter + 1):
        # Update x in place: later components use newly updated values.
        for i in range(n):
            total = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - total) / A[i, i]

        r = residual_inf(A, b, x)
        if r < tol:
            return x.copy(), r, sweep, "converged"

    return x.copy(), r, max_iter, "max_iter"


def sor(A, b, omega=OMEGA, tol=TOL, max_iter=MAX_SWEEPS):
    n = len(b)
    x = np.zeros(n)

    for sweep in range(1, max_iter + 1):
        for i in range(n):
            total = sum(A[i, j] * x[j] for j in range(n) if j != i)
            gs_value = (b[i] - total) / A[i, i]
            x[i] = (1 - omega) * x[i] + omega * gs_value

        r = residual_inf(A, b, x)
        if r < tol:
            return x.copy(), r, sweep, "converged"

    return x.copy(), r, max_iter, "max_iter"


def p5_jacobi_rotation():
    # P5 option B: one 45-degree orthogonal rotation in the (1, 3) plane.
    C = np.array([[5, 0, 1],
                  [0, -2, 0],
                  [1, 0, 5]], dtype=float)

    s = 1 / np.sqrt(2)
    # Columns of Q are eigenvectors, in the same order as diagonal entries.
    Q = np.array([[s, 0, s],
                  [0, 1, 0],
                  [s, 0, -s]], dtype=float)

    D = Q.T @ C @ Q
    eigenvalues = np.diag(D)
    eigenvectors = [Q[:, i] for i in range(3)]
    residuals = [
        float(np.linalg.norm(C @ eigenvectors[i] -
                             eigenvalues[i] * eigenvectors[i], ord=2))
        for i in range(3)
    ]
    return C, Q, D, eigenvalues, eigenvectors, residuals


def main():
    rows = []

    print("PARTICIPANT 2: ITERATIVE METHODS")
    print("Tolerance =", TOL, "| max sweeps =", MAX_SWEEPS)
    for problem, (A, b) in SYSTEMS.items():
        for method_name, method in [
            ("Jacobi", jacobi),
            ("Gauss-Seidel", gauss_seidel),
            ("SOR (omega=1.1)", sor)
        ]:
            x, r, sweeps, status = method(A, b)
            print(f"\n{problem} | {method_name}")
            print("Solution:", np.array2string(x, precision=10))
            print("Residual:", f"{r:.12e}")
            print("Sweeps:", sweeps)
            print("Status:", status)
            rows.append([problem, method_name, np.array2string(x, precision=12),
                         f"{r:.12e}", sweeps, status])

    print("\nP2 FIRST SWEEP BY HAND")
    print("Jacobi: x=1.2, y=1.3, z=1.4")
    print("Gauss-Seidel: x=1.2, y=1.06, z=0.948")
    print("SOR (omega=1.1): x=1.32, y=1.1396, z=0.998888")

    print("\nP5: JACOBI ORTHOGONAL ROTATION (OPTION B)")
    C, Q, D, vals, vecs, residuals = p5_jacobi_rotation()
    print("Q =\n", Q)
    print("Q.T @ C @ Q =\n", D)
    print("Eigenpairs (eigenvalue, unit eigenvector, residual):")
    for value, vector, r in zip(vals, vecs, residuals):
        print(f"lambda={value:.10f}, v={vector}, residual={r:.3e}")
    print("Maximum eigenpair residual:", f"{max(residuals):.12e}")
    rows.append(["P5", "Jacobi orthogonal rotation",
                 "eigenvalues=" + np.array2string(vals, precision=12),
                 f"{max(residuals):.12e}", 1, "completed"])

    with open("participant2_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["problem", "method", "result", "residual", "updates", "status"])
        writer.writerows(rows)

    print("\nSaved: participant2_results.csv")


if __name__ == "__main__":
    main()
