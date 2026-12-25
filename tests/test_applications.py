import numpy as np
import pytest
from scipy.linalg import expm

from applications import cat_state, digital_cat, fock_ladder, pump, trapping_angle, wigner
from walk import E, G, walls


@pytest.mark.parametrize("target", [1, 4, 13])
def test_ladder(target):
    psi, fidelity = fock_ladder(target)
    assert fidelity == pytest.approx(1)
    assert np.linalg.norm(psi) == pytest.approx(1)
    assert fock_ladder(target, 0.05)[1] == pytest.approx(np.cos(0.025 * np.pi) ** (2 * target))


def test_pump_stops_at_the_target():
    p = pump(5, 300)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert p[-1, 5] > 0.999 and p[:, 6:].max() < 1e-20
    assert walls(trapping_angle(5))[0] == pytest.approx(5)


def test_pump_holds_the_state_against_loss_only():
    p = pump(5, 2000, loss=0.002)[:, 5]
    assert p[500] == pytest.approx(0.876, abs=1e-3) and p[2000] == pytest.approx(p[500], abs=1e-9)
    for leak in ({"angle_error": 0.01}, {"thermal": 0.05}):  # some population crosses the wall
        p = pump(5, 2000, loss=0.002, **leak)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        assert p[2000, 5] < 0.6 * p[500, 5]


def test_pump_agrees_with_the_master_equation():
    target, loss, thermal = 1, 0.01, 0.3
    levels = 5 * (target + 1)
    a, one = np.diag(np.sqrt(np.arange(1, levels)), 1), np.eye(levels)
    term = np.kron([[0, 0], [1, 0]], a)  # |e><g| a
    pulse = expm(trapping_angle(target) / 2 * (term - term.T))
    bath = sum(np.kron(c, c) - (np.kron(c.T @ c, one) + np.kron(one, c.T @ c)) / 2
               for c in (np.sqrt(loss * (thermal + 1)) * a, np.sqrt(loss * thermal) * a.T))
    rho = np.diag(one[0])
    for _ in range(50):
        after = pulse @ np.kron(np.diag([0, 1]), rho) @ pulse.T
        rho = after[:levels, :levels] + after[levels:, levels:]  # forget the qubit
        rho = (expm(bath) @ rho.ravel()).reshape(levels, levels)
    np.testing.assert_allclose(pump(target, 50, loss, thermal)[-1], np.diag(rho), atol=1e-12)


@pytest.mark.parametrize("b", [2.0, 3.0])
def test_error_of_the_digital_cat(b):
    error = 1 - digital_cat(b, 400)[1]
    assert error == pytest.approx((b**4 / 4 + b**2 / 8) / 400**2, rel=0.01)  # first order in 1 / steps


def test_cat_state_is_the_limit_of_small_pulses():
    a = np.diag(np.sqrt(np.arange(1, 60)), 1)
    exact = expm(2.0 * np.kron([[0, -1], [1, 0]], a + a.T))[:, 0]  # exp[-2i sigma_y (a + a^dagger)] |g, 0>
    np.testing.assert_allclose(cat_state(2.0, 60).ravel(), exact, atol=1e-10)


def test_wigner_function():
    x = np.linspace(-6, 6, 121)
    one = wigner(np.array([0, 1.0]), x, x)
    assert one[60, 60] == pytest.approx(-1 / np.pi, rel=1e-6)
    assert one.sum() * 0.1**2 == pytest.approx(1, rel=1e-3)
    n = np.arange(40)
    coherent = 2j**n / np.sqrt(np.cumprod(np.maximum(n, 1.0)))  # |2i>, momentum 2 sqrt 2 and position 0
    p, position = np.unravel_index(wigner(coherent, x, x).argmax(), (121, 121))
    assert x[p] == pytest.approx(2 * np.sqrt(2), abs=0.05) and x[position] == pytest.approx(0)
