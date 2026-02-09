# Givens SA

This folder contains a simple implementation of **simulated annealing (SA)** using
**Givens rotations** to diagonalize a symmetric matrix.
It is written in pure Python (no external dependencies).

The method applies orthogonal similarity transforms:

\[
A_{k+1} = G_k^T A_k G_k
\]

where each \(G_k\) is a Givens rotation on one index pair \((p, q)\).  
SA is used as the acceptance rule so occasional uphill moves are allowed early,
which helps avoid poor local choices.

## Run

From the repository root:

```bash
python givens_sa/givens_sa.py --n 6 --steps 15000 --seed 7
```

Optional flags:

- `--cooling 0.9993` geometric temperature decay
- `--show-matrix` print original and final matrix

## Output

The script prints:

- initial and final off-diagonal Frobenius norm
- accepted move count
- relative reconstruction error using \(A \approx Q \Lambda Q^T\)

Smaller final off-diagonal norm means better diagonalization.
