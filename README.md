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

The script now supports two annealing modes:

- `simulated`: baseline SA acceptance.
- `quantum-mimic`: a quantum-inspired variant that adds heavy-tailed
  "tunneling-like" proposals, multiple trial candidates per step, and a decaying
  field term that gradually reduces to classical SA behavior.

## Run

From the repository root:

```bash
python givens_sa.py --n 6 --steps 15000 --seed 7
```

Optional flags:

- `--cooling 0.9993` geometric temperature decay
- `--annealer simulated|quantum-mimic` choose annealing dynamics
- `--quantum-field 0.45` initial quantum field strength
- `--quantum-decay 0.9995` quantum field decay per iteration
- `--tunneling-prob 0.20` probability of tunneling-like proposal
- `--quantum-candidates 3` proposal count in quantum-mimic mode
- `--show-matrix` print original and final matrix

## Output

The script prints:

- initial and final off-diagonal Frobenius norm
- accepted move count
- relative reconstruction error using \(A \approx Q \Lambda Q^T\)

Smaller final off-diagonal norm means better diagonalization.
