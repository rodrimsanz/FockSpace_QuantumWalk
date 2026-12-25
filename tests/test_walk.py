import numpy as np
import pytest
from scipy.linalg import expm

from walk import (E, G, blue_pulse, fock_state, lamb_dicke_coupling, mandel_q, mean, red_pulse, sqrt_coupling,
                  uniform_coupling, variance, walk, walk_with_dephasing, walls)


def step_of_2023(g, e, theta):
    """Update rules copied from the first version of this repository. Its index l is the level n = l - 2."""
    size = len(g) + 4
    a = np.sqrt(np.maximum(np.arange(size) - 1, 0)) * theta / 2
    g, e = np.pad(g, 2), np.pad(e, 2)
    new_g, new_e = np.zeros((2, size))
    for l in range(2, size - 2):
        new_e[l] = np.sin(a[l - 1]) * (-e[l - 2] * np.sin(a[l - 2]) + g[l - 1] * np.cos(a[l - 2])) + np.cos(
            a[l - 1]) * (e[l] * np.cos(a[l]) + g[l + 1] * np.sin(a[l]))
        new_g[l] = -np.sin(a[l]) * (e[l + 1] * np.cos(a[l + 1]) + g[l + 2] * np.sin(a[l + 1])) + np.cos(
            a[l]) * (-e[l - 1] * np.sin(a[l - 1]) + g[l] * np.cos(a[l - 1]))
    return new_g[2:-2], new_e[2:-2]


def test_one_step_agrees_with_the_first_version():
    rng = np.random.default_rng(0)
    psi = np.zeros((2, 30))
    psi[:, 5:15] = rng.normal(size=(2, 10))
    psi /= np.linalg.norm(psi)
    new, _ = walk(psi, 1, 2.0)
    g, e = step_of_2023(psi[G], psi[E], 2.0)
    np.testing.assert_allclose(new, [g, e], atol=1e-12)


def test_history_agrees_with_the_first_version():
    _, p = walk(fock_state(0, 200, (1.0, 1.0)), 100, 2.0)
    first_version = np.array([3.05350051, 4.72444945, 7.70382745, 7.5679178, 6.307832])
    # the first version added 2 to every level in its averages
    np.testing.assert_allclose(mean(p)[[1, 2, 5, 10, 100]], first_version - 2, atol=1e-7)


def test_pulses_match_the_jaynes_cummings_hamiltonians():
    levels, theta = 12, 0.7
    a = np.diag(np.sqrt(np.arange(1, levels)), 1)
    raise_qubit = np.array([[0, 0], [1, 0]])  # |e><g|
    psi = np.zeros((2, levels))
    psi[:, 2:6] = np.random.default_rng(1).normal(size=(2, 4))
    for pulse, ladder in ((red_pulse, a), (blue_pulse, a.T)):
        term = np.kron(raise_qubit, ladder)
        exact = expm(theta / 2 * (term - term.T)) @ psi.ravel()
        np.testing.assert_allclose(pulse(psi, theta).ravel(), exact, atol=1e-12)


def test_norm_is_conserved_for_thousands_of_steps():
    _, p = walk(fock_state(1, 200, (1.0, 1.0)), 2000, 2.0)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-10)


def test_parity_is_conserved():
    psi, _ = walk(fock_state(0, 60), 25, 1.3)  # from |g, 0> only |g, even> and |e, odd>
    assert np.abs(psi[G, 1::2]).max() < 1e-14 and np.abs(psi[E, 0::2]).max() < 1e-14


def test_exact_wall_cannot_be_crossed():
    theta = 2 * np.pi / np.sqrt(10)  # full turn between |9> and |10>
    assert walls(theta)[0] == pytest.approx(9)
    _, p = walk(fock_state(1, 80, (1.0, 1.0)), 500, theta)
    assert p[:, 10:].max() < 1e-20


def test_equal_hops_are_ballistic_and_growing_hops_are_trapped():
    start = fock_state(1, 400, (1.0, 1.0))
    _, equal = walk(start, 100, 2.0, coupling=uniform_coupling)
    _, trapped = walk(start, 100, 2.0)
    assert mean(equal[100]) == pytest.approx(2 * mean(equal[50]), rel=0.05)
    assert trapped[:, :10].sum(axis=1).min() > 0.9


def test_interference_keeps_the_walker_inside_a_leaky_trap():
    start = fock_state(1, 120, (1.0, 1.0))
    _, quantum = walk(start, 5000, 2.0)
    classical = walk_with_dephasing(start, 5000, 2.0, np.inf)
    assert quantum[4000:, :10].sum(axis=1).mean() == pytest.approx(0.965, abs=0.01)
    assert classical[-1, :10].sum() == pytest.approx(0.822, abs=0.001)


def test_small_pulses_displace_the_oscillator():
    _, p = walk(fock_state(0, 60), 100, 0.03)
    assert mean(p[100]) == pytest.approx(1.5**2, rel=0.01)


def test_dephasing_limits():
    start = fock_state(0, 40)
    _, quantum = walk(start, 15, 0.6)
    np.testing.assert_allclose(walk_with_dephasing(start, 15, 0.6, 0.0), quantum, atol=1e-12)
    classical = walk_with_dephasing(start, 15, 0.6, np.inf)
    hop = np.sin(0.3 * np.sqrt(np.arange(1, 40))) ** 2
    red, blue = np.zeros((2, 80, 80))
    for n in range(39):
        for matrix, low, high in ((red, 40 + n, n + 1), (blue, n, 41 + n)):
            matrix[[low, high], [low, high]] = 1 - hop[n]
            matrix[[low, high], [high, low]] = hop[n]
    red[0, 0] = red[79, 79] = blue[40, 40] = blue[39, 39] = 1  # states without a partner
    p = np.zeros(80)
    p[0] = 1
    for _ in range(15):
        p = blue @ red @ p
    np.testing.assert_allclose(classical[-1], p[:40] + p[40:], atol=1e-12)


def test_couplings():
    n = np.arange(50)
    np.testing.assert_allclose(lamb_dicke_coupling(0)(n), sqrt_coupling(n))
    a = np.diag(np.sqrt(np.arange(1, 150)), 1)
    kick = expm(0.2j * (a + a.T))
    np.testing.assert_allclose(lamb_dicke_coupling(0.2)(n), kick[n, n + 1] / 0.2j, atol=1e-12)


def test_statistics():
    fock = np.eye(20)[7]
    assert mean(fock) == 7 and variance(fock) == 0 and mandel_q(fock) == -1
    coherent = np.exp(-4 + np.arange(60) * np.log(4) - np.cumsum(np.log(np.maximum(np.arange(60), 1))))
    assert mandel_q(coherent) == pytest.approx(0, abs=1e-9)
