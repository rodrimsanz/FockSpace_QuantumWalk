"""Quantum walk on the energy levels of an oscillator, driven through a qubit.

The walker lives on the Fock states |0>, |1>, |2>, ... (the energy levels) and the qubit (g, e) is
the coin. One step is a red pulse followed by a blue pulse:

    red   (Jaynes-Cummings)        |e, n> <-> |g, n+1>
    blue  (anti-Jaynes-Cummings)   |g, n> <-> |e, n+1>

Both rotate their pairs of states by an angle theta * sqrt(n+1), so the chance to hop
depends on where the walker is. States are arrays of shape (2, levels): psi[G], psi[E].
"""

import numpy as np
from scipy.special import eval_genlaguerre

G, E = 0, 1


# --------------------------------------------------------------------------- couplings


def sqrt_coupling(n):
    """Coupling between |n> and |n+1> in the Jaynes-Cummings model."""
    return np.sqrt(n + 1.0)


def uniform_coupling(n):
    """Same coupling for every level: the ordinary quantum walk."""
    return np.ones(np.shape(n))


def lamb_dicke_coupling(eta):
    """Coupling of a trapped ion for any Lamb-Dicke parameter eta. eta = 0 gives sqrt(n+1).

    It is the matrix element <n| exp(i eta (a + a^dagger)) |n+1> divided by i eta.
    """
    def coupling(n):
        return np.exp(-(eta**2) / 2) * eval_genlaguerre(n, 1, eta**2) / np.sqrt(n + 1.0)
    return coupling


# ------------------------------------------------------------------------------ pulses


def _rotate(psi, theta, coupling, lower, upper):
    """Rotate every pair (lower, n) <-> (upper, n+1). Extra axes of psi are kept."""
    n = np.arange(psi.shape[1] - 1)
    angle = (theta / 2 * coupling(n)).reshape(-1, *[1] * (psi.ndim - 2))
    c, s = np.cos(angle), np.sin(angle)
    if lower == G:
        s = -s
    a, b = psi[lower, :-1], psi[upper, 1:]
    out = psi.copy()
    out[lower, :-1], out[upper, 1:] = c * a + s * b, c * b - s * a
    return out


def red_pulse(psi, theta, coupling=sqrt_coupling):
    """exp[theta/2 (|e><g| a - |g><e| a^dagger)]: moves |e, n> to |g, n+1> and back."""
    return _rotate(psi, theta, coupling, lower=E, upper=G)


def blue_pulse(psi, theta, coupling=sqrt_coupling):
    """exp[theta/2 (|e><g| a^dagger - |g><e| a)]: moves |g, n> to |e, n+1> and back."""
    return _rotate(psi, theta, coupling, lower=G, upper=E)


# -------------------------------------------------------------------------------- walk


def fock_state(n, levels, qubit=(1, 0)):
    """|qubit> |n>, with the qubit given by its amplitudes in g and e."""
    qubit = np.asarray(qubit) / np.linalg.norm(qubit)
    psi = np.zeros((2, levels), dtype=qubit.dtype)
    psi[:, n] = qubit
    return psi


def walk(psi, steps, theta, theta_blue=None, coupling=sqrt_coupling):
    """Apply `steps` steps. Returns the final state and P[k, n], the level populations."""
    theta_blue = theta if theta_blue is None else theta_blue
    history = [level_populations(psi)]
    for _ in range(steps):
        psi = blue_pulse(red_pulse(psi, theta, coupling), theta_blue, coupling)
        history.append(level_populations(psi))
    return psi, np.array(history)


def walk_with_dephasing(psi, steps, theta, gamma, coupling=sqrt_coupling):
    """Walk with a noisy oscillator frequency. Returns P[k, n].

    Each pulse adds a random phase n * phi, with a new Gaussian phi of variance gamma. On average
    the coherence between |n> and |m> shrinks by exp(-gamma (n-m)^2 / 2). gamma = 0 is the quantum
    walk and gamma = infinity a classical random walk.
    """
    levels = psi.shape[1]
    n = np.arange(levels)
    distance = np.abs(n[:, None] - n)
    with np.errstate(invalid="ignore"):
        damping = np.where(distance == 0, 1.0, np.exp(-gamma * distance**2 / 2))[None, :, None, :]
    rho = np.einsum("an,bm->anbm", psi, psi.conj())

    def apply(pulse, rho):
        half = pulse(rho, theta, coupling)  # acts on the first pair of axes
        return pulse(half.transpose(2, 3, 0, 1), theta, coupling).transpose(2, 3, 0, 1) * damping

    history = [np.einsum("anan->n", rho).real]
    for _ in range(steps):
        rho = apply(blue_pulse, apply(red_pulse, rho))
        history.append(np.einsum("anan->n", rho).real)
    return np.array(history)


def walls(theta, count=3):
    """Levels n where the pulse between n and n+1 is a full turn, for the sqrt(n+1) coupling."""
    return (2 * np.pi * np.arange(1, count + 1) / theta) ** 2 - 1


# ------------------------------------------------------------------------- observables


def level_populations(psi):
    return np.sum(np.abs(psi) ** 2, axis=0)


def mean(p):
    return p @ np.arange(p.shape[-1])


def variance(p):
    return p @ np.arange(p.shape[-1]) ** 2 - mean(p) ** 2


def mandel_q(p):
    """(variance - mean) / mean: -1 for a Fock state, 0 for a coherent state, more for wider ones."""
    level = np.asarray(mean(p))
    return np.divide(variance(p) - level, level, out=np.zeros(level.shape), where=level > 0)
