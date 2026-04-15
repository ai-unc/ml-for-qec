import itertools

import torch


# =============================================
# Pauli string utilities
# =============================================

def pauli_to_binary(pauli_str):
    n = len(pauli_str)
    x = torch.zeros(n, dtype=torch.uint8)
    z = torch.zeros(n, dtype=torch.uint8)
    for i in range(n):
        if pauli_str[i] == "X":
            x[i] = 1
        elif pauli_str[i] == "Z":
            z[i] = 1
        elif pauli_str[i] == "Y":
            x[i] = 1
            z[i] = 1
    return torch.cat((x, z))


def binary_to_pauli(binary_vector):
    n = len(binary_vector)
    mid = n // 2
    pauli = ""
    x = binary_vector[0:mid]
    z = binary_vector[mid:n]
    for i in range(mid):
        if x[i] == 1 and z[i] == 0:
            pauli += "X"
        elif x[i] == 0 and z[i] == 1:
            pauli += "Z"
        elif x[i] == 1 and z[i] == 1:
            pauli += "Y"
        else:
            pauli += "I"
    return pauli


def symplectic_inner_product(v1, v2):
    n = len(v1)
    mid = n // 2
    x1 = v1[0:mid].long()
    z1 = v1[mid:n].long()
    x2 = v2[0:mid].long()
    z2 = v2[mid:n].long()
    return (torch.dot(x1, z2) + torch.dot(z1, x2)) % 2


# =============================================
# GF(2) linear algebra
# =============================================

def row_reduce_gf2(matrix):
    """
    Gaussian elimination over GF(2).

    Returns:
        rref      - reduced row echelon form (same shape as input)
        pivot_cols - list of pivot column indices
        rank      - number of independent rows
    """
    mat = matrix.clone().long()
    m, n = mat.shape
    pivot_row = 0
    pivot_cols = []
    for col in range(n):
        # Find a pivot in this column at or below pivot_row
        found = next(
            (row for row in range(pivot_row, m) if mat[row, col].item() == 1),
            -1,
        )
        if found == -1:
            continue
        mat[[pivot_row, found]] = mat[[found, pivot_row]]
        pivot_cols.append(col)
        # Eliminate all other rows
        for row in range(m):
            if row != pivot_row and mat[row, col].item() == 1:
                mat[row] = (mat[row] + mat[pivot_row]) % 2
        pivot_row += 1
    return mat, pivot_cols, pivot_row


def gf2_null_space(M):
    """
    Basis for the null space of M over GF(2).

    M shape: (m, n). Returns list of n-dimensional long tensors.
    """
    rref, pivot_cols, _ = row_reduce_gf2(M)
    n = M.shape[1]
    pivot_set = set(pivot_cols)
    free_cols = [j for j in range(n) if j not in pivot_set]

    null_vecs = []
    for free_j in free_cols:
        v = torch.zeros(n, dtype=torch.long)
        v[free_j] = 1
        for k, p in enumerate(pivot_cols):
            v[p] = rref[k, free_j].item()
        null_vecs.append(v)
    return null_vecs


def in_span_gf2(v, rref, rank):
    """
    Check whether vector v lies in the row span of rref (already in RREF form).

    v    - 1-D long tensor of length n
    rref - 2-D long tensor (m, n) in RREF
    rank - number of non-zero rows in rref
    """
    n = v.shape[0]
    v_work = v.clone().long()
    for i in range(rank):
        # Find pivot column of row i
        pivot = next((j for j in range(n) if rref[i, j].item() == 1), -1)
        if pivot == -1:
            break
        if v_work[pivot].item() == 1:
            v_work = (v_work + rref[i]) % 2
    return torch.all(v_work == 0).item()


# =============================================
# Stabilizer code utilities
# =============================================

def commutes(v1, v2):
    """Return True if two Pauli binary vectors commute."""
    return symplectic_inner_product(v1, v2).item() == 0


def all_commute(generators):
    """Return True if every pair of generators commutes."""
    for i in range(len(generators)):
        for j in range(i + 1, len(generators)):
            if not commutes(generators[i], generators[j]):
                return False
    return True


def are_independent(generators):
    """Return True if generators are linearly independent over GF(2)."""
    if not generators:
        return True
    mat = torch.stack([g.long() for g in generators])
    _, _, rank = row_reduce_gf2(mat)
    return rank == len(generators)


def compute_syndrome(generators, error):
    """
    Syndrome of error against stabilizer generators.

    Args:
        generators - list of 2n binary vectors (stabilizer generators)
        error      - 2n binary vector (error Pauli)

    Returns:
        uint8 tensor of length len(generators), one bit per generator
    """
    bits = [symplectic_inner_product(g, error).item() for g in generators]
    return torch.tensor(bits, dtype=torch.uint8)


def pauli_weight(binary_vector):
    """Number of non-identity (X, Y, or Z) positions in a Pauli binary vector."""
    n = len(binary_vector) // 2
    x = binary_vector[:n].long()
    z = binary_vector[n:].long()
    return int(((x | z) > 0).sum().item())


def find_logical_operators(generators, n):
    """
    Find logical operators for an [[n, k]] stabilizer code.

    Algorithm:
      1. Build symplectic-dual matrix M = [H_Z | H_X] (rows of M encode the
         commutativity constraints: P commutes with g_i iff M_i · P = 0 mod 2).
      2. The null space of M is the centralizer of S, dimension n + k.
      3. Collect null-space vectors not in the stabilizer group S — these are
         the 2k logical operators.

    Returns:
        List of 2k long tensors (2n-dimensional binary vectors).
        Pairs are NOT yet canonicalized into X_L / Z_L pairs; use
        symplectic_inner_product to identify which pairs anticommute.

    Raises:
        ValueError if the generators do not form a valid stabilizer group.
    """
    m = len(generators)
    k = n - m
    if k == 0:
        return []
    if not all_commute(generators):
        raise ValueError("Generators do not commute — not a valid stabilizer group.")

    H = torch.stack([g.long() for g in generators])  # (m, 2n)
    A = H[:, :n]   # X parts
    B = H[:, n:]   # Z parts

    # M: commutativity constraint matrix.  P commutes with g_i  ⟺  M_i · P = 0
    M = torch.cat([B, A], dim=1)  # (m, 2n)

    centralizer_basis = gf2_null_space(M)  # n+k vectors spanning N(S)

    H_rref, _, H_rank = row_reduce_gf2(H)

    logical_ops = []
    for v in centralizer_basis:
        if not in_span_gf2(v, H_rref, H_rank):
            logical_ops.append(v.clone())
            if len(logical_ops) == 2 * k:
                break

    return logical_ops


def code_distance(generators, n):
    """
    Brute-force code distance of an [[n, k, d]] stabilizer code.

    Enumerates all Pauli operators in order of increasing weight and returns
    the minimum weight of any operator in N(S) \\ S (normalizer minus stabilizer).

    Complexity: O(3^n * C(n, d)) — feasible for n <= 10.

    Returns:
        d  (int) if k > 0
        -1 if k = 0 (no logical qubits encoded)

    Raises:
        ValueError for n > 10.
    """
    k = n - len(generators)
    if k == 0:
        return -1
    if n > 10:
        raise ValueError("Brute-force code_distance is only feasible for n ≤ 10.")

    H = torch.stack([g.long() for g in generators])
    H_rref, _, H_rank = row_reduce_gf2(H)

    for weight in range(1, n + 1):
        for positions in itertools.combinations(range(n), weight):
            for pauli_types in itertools.product([1, 2, 3], repeat=weight):
                # Build binary vector: 1=X, 2=Z, 3=Y
                v = torch.zeros(2 * n, dtype=torch.long)
                for pos, ptype in zip(positions, pauli_types):
                    if ptype == 1:
                        v[pos] = 1
                    elif ptype == 2:
                        v[n + pos] = 1
                    else:           # Y
                        v[pos] = 1
                        v[n + pos] = 1

                # Must commute with every generator
                if any(symplectic_inner_product(v, g).item() == 1 for g in generators):
                    continue

                # Must not be in the stabilizer group
                if not in_span_gf2(v, H_rref, H_rank):
                    return weight

    return n + 1  # should not be reached for k > 0


# =============================================
# Clifford Simulator  (Aaronson-Gottesman tableau)
# =============================================

class CliffordSimulator:
    """
    Stabilizer-state simulator using the Aaronson-Gottesman tableau.

    Tableau layout — (2n × 2n+1) uint8 matrix:
      rows  0 .. n-1 :    destabilizer generators
      rows  n .. 2n-1:    stabilizer generators
      cols  0 .. n-1 :    X part  (one column per qubit)
      cols  n .. 2n-1:    Z part
      col   2n        :   phase bit r  (0 = +1,  1 = −1)

    Supported gates (generators of the full Clifford group):
      H  — Hadamard
      S  — Phase / √Z
      CNOT — controlled-NOT
    """

    def __init__(self, n: int):
        self.n = n
        self.tableau = self._init_zero_state()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_zero_state(self):
        """Tableau for |0 ... 0⟩: destabilizers = X_i, stabilizers = Z_i."""
        n = self.n
        tab = torch.zeros(2 * n, 2 * n + 1, dtype=torch.uint8)
        for i in range(n):
            tab[i, i] = 1            # destabilizer i: X_i
            tab[n + i, n + i] = 1    # stabilizer   i: Z_i
        return tab

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _g(x1, z1, x2, z2):
        """
        Phase contribution (in i-units) when multiplying two single-qubit Paulis.

        Encodes Table 1 of Aaronson & Gottesman (2004).
        Returns an integer in {-1, 0, 1}; the actual phase factor is i^g.
        """
        if x1 == 0 and z1 == 0:
            return 0
        if x1 == 1 and z1 == 1:
            return z2 - x2
        if x1 == 1 and z1 == 0:
            return z2 * (2 * x2 - 1)
        # x1 == 0, z1 == 1
        return x2 * (1 - 2 * z2)

    def _rowsum(self, h: int, i: int):
        """
        Multiply row h by row i in-place (Pauli product), tracking the phase.

        Implements Algorithm 1 (rowsum) from Aaronson & Gottesman (2004).
        """
        n = self.n
        tab = self.tableau
        g_sum = sum(
            self._g(
                tab[i, j].item(),     tab[i, j + n].item(),
                tab[h, j].item(),     tab[h, j + n].item(),
            )
            for j in range(n)
        )
        new_phase = (2 * int(tab[h, 2 * n]) + 2 * int(tab[i, 2 * n]) + g_sum) % 4
        tab[h, 2 * n] = new_phase // 2
        tab[h, :2 * n] ^= tab[i, :2 * n]

    # ------------------------------------------------------------------
    # Clifford gates
    # ------------------------------------------------------------------

    def apply_h(self, qubit: int):
        """Hadamard on qubit: swaps X ↔ Z, flips phase when both are set."""
        n, a = self.n, qubit
        tab = self.tableau
        for i in range(2 * n):
            tab[i, 2 * n] ^= tab[i, a] & tab[i, a + n]
            tab[i, a], tab[i, a + n] = tab[i, a + n].clone(), tab[i, a].clone()

    def apply_s(self, qubit: int):
        """Phase gate S on qubit: maps X → Y, Z → Z."""
        n, a = self.n, qubit
        tab = self.tableau
        for i in range(2 * n):
            tab[i, 2 * n] ^= tab[i, a] & tab[i, a + n]
            tab[i, a + n] ^= tab[i, a]

    def apply_cnot(self, control: int, target: int):
        """CNOT: propagates X forward, Z backward, updates phase accordingly."""
        n, a, b = self.n, control, target
        tab = self.tableau
        for i in range(2 * n):
            tab[i, 2 * n] ^= (
                tab[i, a] & tab[i, b + n] & (tab[i, b] ^ tab[i, a + n] ^ 1)
            )
            tab[i, b]     ^= tab[i, a]
            tab[i, a + n] ^= tab[i, b + n]

    # Derived gates built from H, S, CNOT
    def apply_cz(self, qubit1: int, qubit2: int):
        """Controlled-Z: H · CNOT · H on target."""
        self.apply_h(qubit2)
        self.apply_cnot(qubit1, qubit2)
        self.apply_h(qubit2)

    def apply_swap(self, qubit1: int, qubit2: int):
        """SWAP: three CNOTs."""
        self.apply_cnot(qubit1, qubit2)
        self.apply_cnot(qubit2, qubit1)
        self.apply_cnot(qubit1, qubit2)

    def apply_sdg(self, qubit: int):
        """S† (S-dagger): S applied three times."""
        self.apply_s(qubit)
        self.apply_s(qubit)
        self.apply_s(qubit)

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def measure(self, qubit: int, force_outcome: int | None = None) -> int:
        """
        Measure qubit in the computational (Z) basis.

        Implements the measurement algorithm of Aaronson & Gottesman (2004).

        Args:
            qubit        - index of qubit to measure (0-indexed)
            force_outcome - if provided, use this bit as the random measurement
                            outcome (useful for reproducible tests)

        Returns:
            0 or 1 (the measurement result)
        """
        n, a = self.n, qubit
        tab = self.tableau

        # Find first stabilizer row that anticommutes with Z_a (x-bit set at column a)
        p = next(
            (i for i in range(n, 2 * n) if tab[i, a].item() == 1),
            -1,
        )

        if p != -1:
            # Random-outcome branch
            for i in range(2 * n):
                if i != p and tab[i, a].item() == 1:
                    self._rowsum(i, p)
            tab[p - n, :] = tab[p, :].clone()   # save old stabilizer as destabilizer
            tab[p, :] = 0
            tab[p, a + n] = 1                   # new stabilizer: Z_a
            outcome = (
                force_outcome
                if force_outcome is not None
                else int(torch.randint(0, 2, (1,)).item())
            )
            tab[p, 2 * n] = outcome
            return outcome

        # Deterministic-outcome branch: scratch-row computation
        scratch = torch.zeros(2 * n + 1, dtype=torch.uint8)
        for i in range(n):
            if tab[i, a].item() == 1:   # destabilizer i anticommutes with Z_a
                si = i + n
                g_sum = sum(
                    self._g(
                        tab[si, j].item(),     tab[si, j + n].item(),
                        scratch[j].item(),     scratch[j + n].item(),
                    )
                    for j in range(n)
                )
                new_phase = (
                    2 * int(scratch[2 * n]) + 2 * int(tab[si, 2 * n]) + g_sum
                ) % 4
                scratch[2 * n] = new_phase // 2
                scratch[:2 * n] ^= tab[si, :2 * n]

        return int(scratch[2 * n])

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_stabilizers(self):
        """Return stabilizer generators as a list of 2n uint8 tensors (no phase)."""
        n = self.n
        return [self.tableau[n + i, :2 * n].clone() for i in range(n)]

    def get_stabilizer_phases(self):
        """Return phase bits (0 = +, 1 = −) for each stabilizer generator."""
        n = self.n
        return [int(self.tableau[n + i, 2 * n]) for i in range(n)]

    def get_check_matrix(self):
        """Return the (n × 2n) check matrix of stabilizer generators (uint8)."""
        n = self.n
        return self.tableau[n:2 * n, :2 * n].clone()

    def get_tableau_tensor(self):
        """Flatten the full tableau to a 1-D float tensor (use as RL observation)."""
        return self.tableau.float().flatten()

    def clone(self):
        """Return a deep copy of this simulator."""
        new_sim = CliffordSimulator(self.n)
        new_sim.tableau = self.tableau.clone()
        return new_sim

    def reset(self):
        """Reset to |0 ... 0⟩."""
        self.tableau = self._init_zero_state()

    def __repr__(self):
        n = self.n
        stabs  = self.get_stabilizers()
        phases = self.get_stabilizer_phases()
        lines  = [
            f"  g{i}: {'−' if r else '+'}{binary_to_pauli(g)}"
            for i, (g, r) in enumerate(zip(stabs, phases))
        ]
        return f"CliffordSimulator(n={n})\nStabilizers:\n" + "\n".join(lines)


# =============================================
# RL interface utilities
# =============================================

def get_action_space(n: int):
    """
    Enumerate all elementary Clifford gate actions for n qubits.

    Returns a list of tuples:
      ('H',    qubit)           — n  actions
      ('S',    qubit)           — n  actions
      ('CNOT', control, target) — n*(n-1) actions

    Total: n(n+1) actions.
    """
    actions = []
    for i in range(n):
        actions.append(('H', i))
    for i in range(n):
        actions.append(('S', i))
    for i in range(n):
        for j in range(n):
            if i != j:
                actions.append(('CNOT', i, j))
    return actions


def apply_action(sim: CliffordSimulator, action: tuple):
    """Apply an action tuple returned by get_action_space to a CliffordSimulator."""
    gate = action[0]
    if gate == 'H':
        sim.apply_h(action[1])
    elif gate == 'S':
        sim.apply_s(action[1])
    elif gate == 'CNOT':
        sim.apply_cnot(action[1], action[2])
    else:
        raise ValueError(f"Unknown gate '{gate}'. Expected 'H', 'S', or 'CNOT'.")


def evaluate_code(generators, n: int):
    """
    Compute the [[n, k, d]] parameters of the code defined by generators.

    Args:
        generators - list of 2n binary vectors (stabilizer generators)
        n          - number of physical qubits

    Returns:
        (k, d) where:
          k = number of logical qubits  (-1 if generators are invalid / non-commuting)
          d = code distance             (-1 if k = 0 or n > 10)
    """
    if not generators:
        return n, -1
    if not all_commute(generators):
        return -1, -1
    k = n - len(generators)
    try:
        d = code_distance(generators, n)
    except ValueError:
        d = -1
    return k, d