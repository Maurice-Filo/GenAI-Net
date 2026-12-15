"""Exact structural maxRPA certificates (PNAS 2022, doi:10.1073/pnas.2207802119,
corrected in doi:10.1073/pnas.2315593120).

Standard library only. A and S have species rows and reaction columns. Reactant
lists, including catalysts and multiplicities, are mandatory. All columns have
independently variable positive effective rate constants; input multipliers must
be held at positive constants. This is a structural test, not a stability proof.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
from numbers import Integral


def _affine_solve(matrix, rhs, ncols):
    """Return rational particular solution, nullspace basis, and rank."""
    rows = [[Fraction(v) for v in row] + [Fraction(b)]
            for row, b in zip(matrix, rhs)]
    pivots = []
    for j in range(ncols):
        pivot = next((i for i in range(len(pivots), len(rows))
                      if rows[i][j]), None)
        if pivot is None:
            continue
        i = len(pivots)
        rows[i], rows[pivot] = rows[pivot], rows[i]
        scale = rows[i][j]
        rows[i] = [v / scale for v in rows[i]]
        for k in range(len(rows)):
            if k != i and rows[k][j]:
                scale = rows[k][j]
                rows[k] = [a - scale*b for a, b in zip(rows[k], rows[i])]
        pivots.append(j)
    if any(not any(row[:ncols]) and row[-1] for row in rows):
        return None, [], len(pivots)
    particular = [Fraction(0)] * ncols
    for i, j in enumerate(pivots):
        particular[j] = rows[i][-1]
    basis = []
    for j in range(ncols):
        if j not in pivots:
            v = [Fraction(int(k == j)) for k in range(ncols)]
            for i, k in enumerate(pivots):
                v[k] = -rows[i][j]
            basis.append(v)
    return particular, basis, len(pivots)


def matrices_from_reactions(reactions, species=None):
    """Accept serialize_crn parameter records or project MassAction objects.

    No attempt is made to recover A from S or parse display reaction strings.
    Non-mass-action kinetics are rejected, even when reactant labels exist.
    """
    complexes = []
    for r in reactions:
        if isinstance(r, dict):
            s = r.get("structure", r)
            kind = s.get("type")
            if "reactants" not in s or "products" not in s:
                raise ValueError("Explicit reactants and products are required")
            a, b = s["reactants"], s["products"]
        else:
            kind = type(r).__name__
            a, b = r.reactant_labels, r.product_labels
        if kind != "MassAction":
            raise ValueError(f"Unsupported kinetics: {kind!r}; require MassAction")
        if (not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple))
                or any(not isinstance(x, str) or not x for x in (*a, *b))):
            raise ValueError("Complexes must be lists of nonempty species labels")
        complexes.append((Counter(a), Counter(b)))
    if not complexes:
        raise ValueError("At least one reaction is required")
    involved = set().union(*(set(a) | set(b) for a, b in complexes))
    labels = sorted(involved) if species is None else list(species)
    if not labels or len(set(labels)) != len(labels) or not involved <= set(labels):
        raise ValueError("Species must be unique and include every reaction species")
    A = [[a[x] for a, b in complexes] for x in labels]
    S = [[b[x] - a[x] for a, b in complexes] for x in labels]
    return labels, A, S


def _validate_matrices(A, S):
    if not A or len(A) != len(S) or not A[0]:
        raise ValueError("A and S must be nonempty with equal dimensions")
    m = len(A[0])
    if any(len(row) != m for row in [*A, *S]):
        raise ValueError("A and S must be rectangular with equal dimensions")
    if any(not isinstance(x, Integral) or isinstance(x, bool)
           for row in [*A, *S] for x in row):
        raise ValueError("Stoichiometry must contain exact integers")
    if any(a < 0 or a + s < 0
           for ar, sr in zip(A, S) for a, s in zip(ar, sr)):
        raise ValueError("Reactant and product stoichiometries must be nonnegative")


def check_pair(A, S, output, a, b):
    """Check an ordered pair; indices are zero-based. Return JSON-safe evidence.

    q is unrestricted. Kappa is either fixed by the affine system or can take
    every real value. In the latter case we construct a solution at kappa=1;
    otherwise a fixed nonpositive kappa is explicitly rejected. No tolerances
    or arbitrary bounds on q are used.
    """
    _validate_matrices(A, S)
    n, m = len(A), len(A[0])
    if not 0 <= output < n or not (0 <= a < m and 0 <= b < m) or a == b:
        raise ValueError("Invalid output or distinct reaction-pair indices")
    d = int(A[output][b] - A[output][a])
    mismatch = [i for i in range(n) if i != output and A[i][a] != A[i][b]]
    base = dict(output_index=output, a=a, b=b, d=d, passed=False)
    if mismatch:
        return dict(base, reason="nonoutput_reactants_differ", mismatch_species=mismatch)
    if d == 0:
        return dict(base, reason="zero_output_exponent_difference")
    matrix = [[S[i][j] for i in range(n)] + [-int(j == a)]
              for j in range(m)]
    rhs = [-int(j == b) for j in range(m)]
    solution, basis, _ = _affine_solve(matrix, rhs, n + 1)
    if solution is None:
        return dict(base, reason="linear_system_inconsistent")
    changing = next((v for v in basis if v[-1]), None)
    kappa_free = changing is not None
    if changing is not None:
        scale = (1 - solution[-1]) / changing[-1]
        solution = [x + scale*v for x, v in zip(solution, changing)]
    if solution[-1] <= 0:
        return dict(base, reason="no_positive_kappa", fixed_kappa=str(solution[-1]))
    q, kappa = solution[:-1], solution[-1]
    # Independently substitute the certificate into the original equation.
    if any(sum(S[i][j]*q[i] for i in range(n))
           != kappa*int(j == a)-int(j == b) for j in range(m)):
        raise ArithmeticError("Internal certificate verification failed")
    zero = [0]*n
    unit = [int(i == output) for i in range(n)]
    ca, cb = [row[a] for row in A], [row[b] for row in A]
    stochastic = (ca == zero and cb == unit) or (cb == zero and ca == unit)
    return dict(base, passed=True, reason="structural_certificate",
                q=list(map(str, q)), kappa=str(kappa), kappa_free=kappa_free,
                solution_dimension=len(basis),
                setpoint=f"({kappa} * k[{a}] / k[{b}])^(1/({d}))",
                stochastic_reactants=stochastic,
                stochastic_reason=("null_and_output_complexes" if stochastic else
                                   "requires_exact_null_and_single_output_complexes"))


def check_network(reactions, species=None, outputs=None, pairs=None):
    """Enumerate all species/pairs when omitted; one orientation per pair.

    Reversing a passing pair gives the equivalent certificate
    (q'=-q/kappa, kappa'=1/kappa, d'=-d).
    Conserved linear combinations are returned as a basis of ker(S.T).
    No certificate is promoted to a dynamical maxRPA guarantee.
    """
    labels, A, S = matrices_from_reactions(reactions, species)
    chosen = labels if outputs is None else list(outputs)
    if any(x not in labels for x in chosen):
        raise ValueError("Unknown designated output")
    candidate_pairs = list(combinations(range(len(reactions)), 2) if pairs is None else pairs)
    results = [dict(check_pair(A, S, labels.index(x), a, b), output=x)
               for x in chosen for a, b in candidate_pairs]
    _, conservation, rank = _affine_solve(list(map(list, zip(*S))),
                                         [0]*len(reactions), len(labels))
    return dict(species=labels, A=A, S=S, rank=rank,
                full_row_rank=rank == len(labels),
                conservation_basis=[list(map(str, v)) for v in conservation],
                assumptions=dict(independent_positive_effective_rates="required",
                                 positive_attracting_equilibria="not_checked",
                                 stochastic_ergodicity_and_moment_conditions="not_checked"),
                pairs=results)


def main():
    """JSON CLI: reactions plus optional species, outputs, and zero-based pairs."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    if isinstance(payload, list):
        payload = {"reactions": payload}
    result = check_network(**payload)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
