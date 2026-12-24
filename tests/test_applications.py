import numpy as np
import pytest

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


def test_loss_lowers_the_population_but_keeps_it_steady():
    p = pump(5, 600, loss=0.002, thermal=0.05)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert 0.6 < p[-1, 5] < pump(5, 600, loss=0.002)[-1, 5] < 1
    assert p[-1, 5] == pytest.approx(p[-50, 5], abs=0.03)


def test_digital_cat_converges():
    errors = [1 - digital_cat(2.0, steps)[1] for steps in (20, 40, 80)]
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(4, rel=0.1)


def test_cat_state_is_normalised():
    psi = cat_state(2.0, 60)
    assert np.sum(psi**2) == pytest.approx(1)
    assert np.sum(psi[G, 1::2] ** 2) == np.sum(psi[E, 0::2] ** 2) == 0


def test_wigner_function():
    x = np.linspace(-6, 6, 121)
    one = wigner(np.array([0, 1.0]), x, x)
    assert one[60, 60] == pytest.approx(-1 / np.pi, rel=1e-6)
    assert one.sum() * 0.1**2 == pytest.approx(1, rel=1e-3)
