"""What the pulses of the walk are good for: Fock states, stabilisation and cat states."""

import numpy as np
from scipy.linalg import expm

from walk import E, G, blue_pulse, fock_state, red_pulse, walk

# ------------------------------------------------------------------ climbing the ladder


def fock_ladder(target, angle_error=0.0):
    """Prepare |target> from |g, 0> with alternating blue and red pi-pulses.

    Each pulse is tuned to its level, theta = pi / sqrt(n+1). All angles are wrong by the
    same fraction `angle_error`. Returns the state and its fidelity.
    """
    psi = fock_state(0, target + 3)
    for n in range(target):
        pulse = blue_pulse if n % 2 == 0 else red_pulse
        psi = pulse(psi, np.pi / np.sqrt(n + 1) * (1 + angle_error))
    return psi, float(np.abs(psi[E if target % 2 else G, target]) ** 2)


# -------------------------------------------------------- pumping into a trapping state


def trapping_angle(target):
    """Red pulse that is a full turn between |target> and |target + 1>."""
    return 2 * np.pi / np.sqrt(target + 1)


def pump(target, cycles, loss=0.0, thermal=0.0, angle_error=0.0):
    """Repeat: reset the qubit to e, apply the red pulse. The walker climbs and stops at the wall.

    The energy decays at a rate `loss` per cycle, to an environment with `thermal` quanta on
    average. The qubit always starts in e, so the populations follow a closed equation.
    Returns P[cycle, n], starting from |0>.
    """
    levels = 5 * (target + 1)  # the second wall, at 4 * (target + 1) - 1, is inside
    n = np.arange(levels)
    up = np.sin(trapping_angle(target) * (1 + angle_error) * np.sqrt(n + 1) / 2) ** 2
    up[-1] = 0
    hop = np.diag(1 - up) + np.diag(up[:-1], -1)
    down_rate, up_rate = loss * (thermal + 1) * n, loss * thermal * (n + 1.0)
    up_rate[-1] = 0
    bath = expm(np.diag(-down_rate - up_rate) + np.diag(down_rate[1:], 1) + np.diag(up_rate[:-1], -1))
    p = np.zeros((cycles + 1, levels))
    p[0, 0] = 1
    for k in range(cycles):
        p[k + 1] = bath @ hop @ p[k]
    return p


# -------------------------------------------------------- cat states from small rotations


def cat_state(displacement, levels):
    """Limit of many small steps, exp[-i b sigma_y (a + a^dagger)] |g, 0>, with b = displacement.

    It is (|+y>|-ib> + |-y>|ib>) / sqrt 2: two coherent states, one for each state |g> +- i|e> of
    the qubit. In the basis g, e the amplitudes are real: g holds the even levels and e the odd ones.
    """
    n = np.arange(levels)
    log_factorial = np.concatenate([[0], np.cumsum(np.log(n[1:]))])
    size = np.exp(-(displacement**2) / 2 + n * np.log(displacement) - log_factorial / 2)
    psi = np.zeros((2, levels))
    psi[G, ::2] = (size * np.where(n % 4 == 0, 1, -1))[::2]
    psi[E, 1::2] = (size * np.where(n % 4 == 1, 1, -1))[1::2]
    return psi


def digital_cat(displacement, steps, levels=120):
    """The same state from a walk with a finite number of steps, and its fidelity."""
    psi, _ = walk(fock_state(0, levels, (1.0, 0.0)), steps, 2 * displacement / steps)
    return psi, float(np.abs(np.vdot(cat_state(displacement, levels), psi)) ** 2)


def wigner(amplitudes, x, p):
    """Wigner function W[p, x] of a pure oscillator state given by its Fock amplitudes.

    Units: x = (a + a^dagger) / sqrt 2 and hbar = 1. The integral of W is 1 and |W| <= 1/pi.
    """
    y = np.linspace(-9, 9, 721)
    points = np.concatenate([x[:, None] + y, x[:, None] - y])
    wave = np.zeros(points.shape, dtype=complex)
    previous, current = np.zeros(points.shape), np.pi**-0.25 * np.exp(-(points**2) / 2)
    for n, c in enumerate(amplitudes):
        wave += c * current
        previous, current = current, np.sqrt(2 / (n + 1)) * points * current - np.sqrt(n / (n + 1)) * previous
    plus, minus = np.split(wave, 2)
    phase = np.exp(2j * np.outer(y, p))
    return np.real((plus.conj() * minus) @ phase).T * (y[1] - y[0]) / np.pi
