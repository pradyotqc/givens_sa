"""Annealing with Givens rotations for symmetric matrix diagonalization."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass

Matrix = list[list[float]]


@dataclass
class SAResult:
    diagonalized: Matrix
    orthogonal: Matrix
    initial_offdiag_norm: float
    final_offdiag_norm: float
    accepted_moves: int
    iterations: int
    annealer: str


def _copy_matrix(matrix: Matrix) -> Matrix:
    return [row[:] for row in matrix]


def _identity(n: int) -> Matrix:
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = 1.0
    return matrix


def _is_square(matrix: Matrix) -> bool:
    return all(len(row) == len(matrix) for row in matrix)


def _is_symmetric(matrix: Matrix, atol: float = 1e-12) -> bool:
    n = len(matrix)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(matrix[i][j] - matrix[j][i]) > atol:
                return False
    return True


def offdiag_frobenius_norm(matrix: Matrix) -> float:
    n = len(matrix)
    offdiag_sq = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                offdiag_sq += matrix[i][j] * matrix[i][j]
    return math.sqrt(max(offdiag_sq, 0.0))


def _frobenius_norm(matrix: Matrix) -> float:
    total = 0.0
    for row in matrix:
        for value in row:
            total += value * value
    return math.sqrt(total)


def _transpose(matrix: Matrix) -> Matrix:
    n = len(matrix)
    return [[matrix[r][c] for r in range(n)] for c in range(n)]


def _matmul(a: Matrix, b: Matrix) -> Matrix:
    n = len(a)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            if aik == 0.0:
                continue
            for j in range(n):
                out[i][j] += aik * b[k][j]
    return out


def random_symmetric_matrix(n: int, seed: int | None = None) -> Matrix:
    rng = random.Random(seed)
    raw = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            out[i][j] = 0.5 * (raw[i][j] + raw[j][i])
    return out


def _rotate_columns_in_place(matrix: Matrix, p: int, q: int, theta: float) -> None:
    c = math.cos(theta)
    s = math.sin(theta)
    n = len(matrix)
    for i in range(n):
        col_p = matrix[i][p]
        col_q = matrix[i][q]
        matrix[i][p] = c * col_p + s * col_q
        matrix[i][q] = -s * col_p + c * col_q


def _givens_similarity(matrix: Matrix, p: int, q: int, theta: float) -> Matrix:
    rotated = _copy_matrix(matrix)

    # Right multiply by G (rotate columns p, q).
    _rotate_columns_in_place(rotated, p, q, theta)

    # Left multiply by G^T (rotate rows p, q).
    c = math.cos(theta)
    s = math.sin(theta)
    row_p = rotated[p][:]
    row_q = rotated[q][:]
    n = len(rotated)
    for j in range(n):
        rotated[p][j] = c * row_p[j] + s * row_q[j]
        rotated[q][j] = -s * row_p[j] + c * row_q[j]

    # Keep numerical symmetry tight.
    for i in range(n):
        for j in range(i + 1, n):
            value = 0.5 * (rotated[i][j] + rotated[j][i])
            rotated[i][j] = value
            rotated[j][i] = value
    return rotated


def _sample_quantum_step(
    rng: random.Random,
    angle_scale: float,
    temperature_ratio: float,
    field_ratio: float,
    tunneling_prob: float,
) -> float:
    # Heavy-tailed jumps mimic tunneling events that can cross local barriers.
    if rng.random() < tunneling_prob * field_ratio:
        cauchy = math.tan(math.pi * rng.uniform(-0.49, 0.49))
        step = angle_scale * (0.15 + field_ratio) * cauchy
    else:
        sigma = angle_scale * (0.15 + temperature_ratio) * (1.0 + 0.5 * field_ratio)
        step = rng.gauss(0.0, sigma)
    return max(min(step, math.pi / 2), -math.pi / 2)


def diagonalize_symmetric_sa(
    matrix: Matrix,
    steps: int = 15_000,
    initial_temp: float | None = None,
    cooling: float = 0.9993,
    angle_scale: float = math.pi / 8,
    seed: int | None = None,
    annealer: str = "simulated",
    quantum_field: float = 0.45,
    quantum_decay: float = 0.9995,
    tunneling_prob: float = 0.20,
    quantum_candidates: int = 3,
) -> SAResult:
    if not matrix or not _is_square(matrix):
        raise ValueError("Input matrix must be square.")
    if not _is_symmetric(matrix):
        raise ValueError("Input matrix must be symmetric.")
    if annealer not in {"simulated", "quantum-mimic"}:
        raise ValueError("annealer must be 'simulated' or 'quantum-mimic'.")
    if quantum_field <= 0.0:
        raise ValueError("quantum_field must be positive.")
    if not (0.0 < quantum_decay <= 1.0):
        raise ValueError("quantum_decay must be in (0, 1].")
    if not (0.0 <= tunneling_prob <= 1.0):
        raise ValueError("tunneling_prob must be between 0 and 1.")
    if quantum_candidates < 1:
        raise ValueError("quantum_candidates must be at least 1.")

    n = len(matrix)
    if n < 2:
        return SAResult(_copy_matrix(matrix), _identity(n), 0.0, 0.0, 0, 0, annealer)

    rng = random.Random(seed)

    current = _copy_matrix(matrix)
    transform = _identity(n)
    current_offdiag = offdiag_frobenius_norm(current)
    best = _copy_matrix(current)
    best_offdiag = current_offdiag
    best_transform = _copy_matrix(transform)
    accepted = 0

    if initial_temp is None:
        initial_temp = max(current_offdiag, 1.0)

    for k in range(steps):
        p = rng.randrange(0, n - 1)
        q = rng.randrange(p + 1, n)

        # Jacobi angle gives a strong local proposal; SA noise enables exploration.
        jacobi_theta = -0.5 * math.atan2(
            2.0 * current[p][q], current[q][q] - current[p][p]
        )
        temp = max(initial_temp * (cooling**k), 1e-15)
        temp_ratio = temp / initial_temp

        if annealer == "quantum-mimic":
            field = max(quantum_field * (quantum_decay**k), 1e-15)
            field_ratio = field / quantum_field

            candidate = None
            candidate_offdiag = float("inf")
            candidate_theta = 0.0
            for _ in range(quantum_candidates):
                theta = jacobi_theta + _sample_quantum_step(
                    rng, angle_scale, temp_ratio, field_ratio, tunneling_prob
                )
                trial = _givens_similarity(current, p, q, theta)
                trial_offdiag = offdiag_frobenius_norm(trial)
                if trial_offdiag < candidate_offdiag:
                    candidate = trial
                    candidate_offdiag = trial_offdiag
                    candidate_theta = theta
            assert candidate is not None  # guarded by quantum_candidates >= 1
            theta = candidate_theta

            delta = candidate_offdiag - current_offdiag
            # The field lowers effective barriers early, then fades to classical SA.
            effective_delta = delta - 0.08 * field
            effective_temp = max(temp + 0.25 * field, 1e-15)
            accept = effective_delta <= 0.0 or rng.random() < math.exp(
                -effective_delta / effective_temp
            )
        else:
            sigma = angle_scale * temp_ratio
            theta = jacobi_theta + rng.gauss(0.0, sigma)
            candidate = _givens_similarity(current, p, q, theta)
            candidate_offdiag = offdiag_frobenius_norm(candidate)
            delta = candidate_offdiag - current_offdiag
            accept = delta <= 0.0 or rng.random() < math.exp(-delta / temp)

        if accept:
            current = candidate
            current_offdiag = candidate_offdiag
            _rotate_columns_in_place(transform, p, q, theta)
            accepted += 1

            if current_offdiag < best_offdiag:
                best = _copy_matrix(current)
                best_offdiag = current_offdiag
                best_transform = _copy_matrix(transform)

    return SAResult(
        diagonalized=best,
        orthogonal=best_transform,
        initial_offdiag_norm=offdiag_frobenius_norm(matrix),
        final_offdiag_norm=best_offdiag,
        accepted_moves=accepted,
        iterations=steps,
        annealer=annealer,
    )


def _relative_reconstruction_error(
    original: Matrix, diagonalized: Matrix, transform: Matrix
) -> float:
    n = len(diagonalized)
    diagonal_only = [[0.0] * n for _ in range(n)]
    for i in range(n):
        diagonal_only[i][i] = diagonalized[i][i]
    reconstructed = _matmul(_matmul(transform, diagonal_only), _transpose(transform))

    numerator = 0.0
    for i in range(n):
        for j in range(n):
            diff = original[i][j] - reconstructed[i][j]
            numerator += diff * diff

    denom = _frobenius_norm(original)
    if denom == 0.0:
        return 0.0
    return math.sqrt(numerator) / denom


def _format_matrix(matrix: Matrix, digits: int = 4) -> str:
    rows = []
    for row in matrix:
        rows.append(
            "["
            + ", ".join(f"{value:>{digits + 7}.{digits}f}" for value in row)
            + "]"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Diagonalize a symmetric matrix using SA or quantum-inspired SA "
            "with Givens rotations."
        )
    )
    parser.add_argument("--n", type=int, default=6, help="Matrix size (n x n).")
    parser.add_argument("--steps", type=int, default=15_000, help="SA iterations.")
    parser.add_argument(
        "--cooling",
        type=float,
        default=0.9993,
        help="Geometric cooling factor in (0, 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for reproducible matrix and annealing moves.",
    )
    parser.add_argument(
        "--show-matrix",
        action="store_true",
        help="Print input and final matrix.",
    )
    parser.add_argument(
        "--annealer",
        choices=("simulated", "quantum-mimic"),
        default="simulated",
        help="Acceptance dynamics: plain SA or a quantum-inspired mimic.",
    )
    parser.add_argument(
        "--quantum-field",
        type=float,
        default=0.45,
        help="Initial field strength for quantum-mimic mode.",
    )
    parser.add_argument(
        "--quantum-decay",
        type=float,
        default=0.9995,
        help="Per-step decay of quantum field in quantum-mimic mode.",
    )
    parser.add_argument(
        "--tunneling-prob",
        type=float,
        default=0.20,
        help="Base probability of heavy-tailed tunneling moves.",
    )
    parser.add_argument(
        "--quantum-candidates",
        type=int,
        default=3,
        help="Number of trial angles per step in quantum-mimic mode.",
    )
    args = parser.parse_args()

    if args.n < 2:
        raise ValueError("--n must be at least 2")
    if not (0.0 < args.cooling < 1.0):
        raise ValueError("--cooling must be between 0 and 1")

    matrix = random_symmetric_matrix(args.n, seed=args.seed)
    result = diagonalize_symmetric_sa(
        matrix,
        steps=args.steps,
        cooling=args.cooling,
        seed=args.seed + 1,
        annealer=args.annealer,
        quantum_field=args.quantum_field,
        quantum_decay=args.quantum_decay,
        tunneling_prob=args.tunneling_prob,
        quantum_candidates=args.quantum_candidates,
    )

    recon_err = _relative_reconstruction_error(
        matrix, result.diagonalized, result.orthogonal
    )

    print("=== Givens Annealing Diagonalization ===")
    print(f"annealer: {result.annealer}")
    print(f"matrix size: {args.n} x {args.n}")
    print(f"iterations: {result.iterations}")
    print(f"accepted moves: {result.accepted_moves}")
    print(f"initial off-diagonal Frobenius norm: {result.initial_offdiag_norm:.6e}")
    print(f"final off-diagonal Frobenius norm:   {result.final_offdiag_norm:.6e}")
    print(f"relative reconstruction error:        {recon_err:.6e}")

    if args.show_matrix:
        print("\nInput symmetric matrix A:")
        print(_format_matrix(matrix))
        print("\nDiagonalized matrix D ~= Q^T A Q:")
        print(_format_matrix(result.diagonalized))


if __name__ == "__main__":
    main()
