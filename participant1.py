"""Computational Mathematics Assignment 2, participant 1: Bekarys Zharylgassyn.

P1-P3: Cramer's rule, Gaussian elimination, Gauss-Jordan.
P4 (option B): LU factorization with partial pivoting.
"""
import csv

import numpy as np

from assignment2 import SYSTEMS, residual_inf

B = np.array([[1, 10, 1],
              [2, 0, 1],
              [3, 3, 2]], dtype=float)


def determinant(A):
    """Determinant by elimination with partial pivoting."""
    U = np.array(A, dtype=float)
    n = len(U)
    det = 1.0
    for k in range(n):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if U[p, k] == 0:
            return 0.0
        if p != k:
            U[[k, p]] = U[[p, k]]
            det = -det  # a row swap changes the sign
        det *= U[k, k]
        for i in range(k + 1, n):
            U[i, k:] -= (U[i, k] / U[k, k]) * U[k, k:]
    return float(det)


def cramer(A, b):
    det_A = determinant(A)
    if abs(det_A) < 1e-12:
        raise ValueError("det(A) = 0: Cramer's rule cannot be used")
    x = np.zeros(len(b))
    for i in range(len(b)):
        A_i = A.copy()
        A_i[:, i] = b  # replace column i with b
        x[i] = determinant(A_i) / det_A
    return x


def gaussian_elimination(A, b, show=False):
    M = np.column_stack((A, b))  # augmented matrix (a new copy)
    n = len(b)
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if M[p, k] == 0:
            raise ValueError("Singular matrix")
        if p != k:
            M[[k, p]] = M[[p, k]]
            if show:
                print(f"  swap R{k + 1} <-> R{p + 1}")
        for i in range(k + 1, n):
            m = M[i, k] / M[k, k]
            M[i] -= m * M[k]
            if show:
                print(f"  m{i + 1}{k + 1} = {m:.6f}, new R{i + 1} = {np.round(M[i], 6)}")
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):  # back substitution
        x[i] = (M[i, -1] - M[i, i + 1:n] @ x[i + 1:]) / M[i, i]
    return x


def gauss_jordan(A, b):
    M = np.column_stack((A, b))
    n = len(b)
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if M[p, k] == 0:
            raise ValueError("Singular matrix")
        if p != k:
            M[[k, p]] = M[[p, k]]
        M[k] /= M[k, k]  # make the pivot equal to 1
        for i in range(n):
            if i != k:  # clear the column above and below
                M[i] -= M[i, k] * M[k]
    return M[:, -1].copy()


def lu_factorization(A):
    """Return P, L, U such that P A = L U."""
    U = np.array(A, dtype=float)
    n = len(U)
    P = np.eye(n)
    L = np.zeros((n, n))
    for k in range(n):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if U[p, k] == 0:
            raise ValueError("Singular matrix")
        if p != k:
            U[[k, p]] = U[[p, k]]
            P[[k, p]] = P[[p, k]]
            L[[k, p]] = L[[p, k]]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i] -= L[i, k] * U[k]
    L += np.eye(n)
    return P, L, U


def lu_inverse(A):
    P, L, U = lu_factorization(A)
    n = len(A)
    X = np.zeros((n, n))
    for j in range(n):
        rhs = P @ np.eye(n)[:, j]
        z = np.zeros(n)
        for i in range(n):  # forward substitution: L z = P e_j
            z[i] = rhs[i] - L[i, :i] @ z[:i]
        for i in range(n - 1, -1, -1):  # back substitution: U y = z
            X[i, j] = (z[i] - U[i, i + 1:] @ X[i + 1:, j]) / U[i, i]
    return P, L, U, X


def merge_results(own_rows):
    """Write results.csv: 20 rows, ordered P1..P5."""
    with open("participant2_results.csv", newline="", encoding="utf-8") as f:
        other_rows = list(csv.reader(f))[1:]
    rows = sorted(own_rows + other_rows, key=lambda row: row[0])
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["problem", "method", "result", "residual", "updates", "status"])
        writer.writerows(rows)
    return len(rows)


def main():
    rows = []
    methods = [("Cramer", cramer),
               ("Gaussian elimination", gaussian_elimination),
               ("Gauss-Jordan", gauss_jordan)]

    for problem, (A, b) in SYSTEMS.items():
        print(f"\n{problem}: det(A) = {determinant(A):.10f} "
              f"(numpy check: {np.linalg.det(A):.10f})")
        for name, method in methods:
            x = method(A, b)
            r = residual_inf(A, b, x)
            print(f"  {name:22s} x = {np.round(x, 10)}  residual = {r:.3e}")
            rows.append([problem, name, np.array2string(x, precision=12),
                         f"{r:.12e}", "", "completed"])

    print("\nP2: Gaussian elimination steps")
    gaussian_elimination(*SYSTEMS["P2"], show=True)

    print("\nP4: LU factorization with partial pivoting")
    P, L, U, X = lu_inverse(B)
    r = float(np.linalg.norm(np.eye(3) - B @ X, ord=np.inf))
    for label, matrix in [("P", P), ("L", L), ("U", U), ("X = B^-1", X)]:
        print(f"{label} =\n{np.round(matrix, 10)}")
    print(f"||I - BX||_inf = {r:.3e}")
    rows.append(["P4", "LU factorization",
                 np.array2string(X, precision=12).replace("\n", ""),
                 f"{r:.12e}", "", "completed"])

    total = merge_results(rows)
    print(f"\nSaved: results.csv ({total} rows)")


if __name__ == "__main__":
    main()
