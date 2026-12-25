"""Draw the figures of the README: python make_figures.py"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from applications import digital_cat, fock_ladder, pump, wigner
from style import CORAL, GREY, INK, MUSTARD, SLATE, TEAL, dots, use_style
from walk import (E, G, fock_state, lamb_dicke_coupling, mean, sqrt_coupling, uniform_coupling, walk,
                  walk_with_dephasing, walls)

FOLDER = Path(__file__).parent / "figures"
HEAT = LinearSegmentedColormap.from_list("heat", ["#fbfaf6", "#f3dcae", MUSTARD, CORAL, "#7d2f3f", INK])
SIGNED = LinearSegmentedColormap.from_list("signed", ["#2f3f7a", SLATE, "#fbfaf6", CORAL, "#8c2f2a"], N=257)


def equal_and_growing_hops(theta=2.0, steps=60, levels=400, shown=100):
    """The same walk with equal hops and with the coupling of an oscillator.

    The line of a wall is between the two levels that it separates.
    """
    start = fock_state(1, levels, (1.0, 1.0))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cases = ((uniform_coupling, "Equal hops: the walker runs away"),
             (sqrt_coupling, r"Coupling that grows as $\sqrt{n+1}$: it is trapped"))
    for ax, (coupling, title) in zip(axes, cases):
        _, p = walk(start, steps, theta, coupling=coupling)
        image = ax.imshow(p[:, :shown].T, origin="lower", aspect="auto", cmap=HEAT,
                          norm=LogNorm(1e-4, 1, clip=True), extent=(-0.5, steps + 0.5, -0.5, shown - 0.5))
        ax.set(title=title, xlabel="steps")
    axes[0].set_ylabel("level n")
    for m, wall in enumerate(walls(theta), 1):
        axes[1].axhline(wall + 0.5, color=INK, lw=1.2, ls="--")
        axes[1].text(steps - 0.5, wall + 1.7, f"wall {m}", ha="right", fontsize=10)
    fig.colorbar(image, ax=axes, label="population", pad=0.01)
    return fig


def trapping(theta=2.0, steps=2000, levels=400):
    """Where the walker spends its time, and how the size of the trap depends on theta."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), width_ratios=(1.35, 1))
    _, p = walk(fock_state(1, levels, (1.0, 1.0)), steps, theta)
    n = np.arange(120)
    axes[0].fill_between(n, p[200:].mean(axis=0)[:120], 1e-9, step="mid", color=CORAL, ec=INK, lw=0.9)
    axes[0].set(yscale="log", ylim=(1e-7, 1), xlim=(-0.5, 119), xlabel="level n", ylabel="average population",
                title=r"Average over 1800 steps, $\theta=2$")
    chance = axes[0].twinx()
    fine = np.linspace(0, 119, 1500)
    chance.plot(fine + 0.5, np.sin(theta * np.sqrt(fine + 1) / 2) ** 2, color=SLATE, lw=1.8)
    chance.set(ylim=(0, 2.6), yticks=[0, 1])
    chance.set_ylabel("chance to hop", color=SLATE, loc="bottom")
    chance.spines["right"].set_visible(True)
    for wall in walls(theta):
        axes[0].axvline(wall + 0.5, color=INK, ls="--", lw=1.2)
    angles = np.array([0.3, 0.4, 0.5, 0.7, 1.0, 1.4, 2.0])
    inside, average = [], []
    for angle in angles:
        _, p = walk(fock_state(1, 1200, (1.0, 1.0)), 2000, angle)
        inside.append(p[200:, : round(walls(angle)[0]) + 1].sum(axis=1).mean())
        average.append(mean(p[200:]).mean())
    axes[1].loglog(angles, [walls(a)[0] for a in angles], color=INK, ls="--",
                   label=r"first wall, $(2\pi/\theta)^2-1$")
    axes[1].loglog(angles, average, ls="", label="average level of the walker", **dots(CORAL))
    for a, y, share in zip(angles, average, inside):
        axes[1].text(a * 0.94, y * 0.9, f"{share:.0%}", ha="right", va="center", fontsize=9, color=GREY)
    axes[1].set(title="Trap size (%: population inside)", xlabel=r"pulse angle $\theta$", ylabel="level n",
                xlim=(0.19, 2.3), ylim=(3, 700))
    axes[1].set_xticks([0.3, 0.5, 1, 2], ["0.3", "0.5", "1", "2"])
    axes[1].minorticks_off()
    axes[1].legend(fontsize=9.5)
    return fig


def cat_states(displacement=3.0):
    """Wigner function of the walker after the same total rotation in 3, 6 and 60 steps."""
    x = np.linspace(-6.5, 6.5, 261)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7), width_ratios=(1, 1, 1, 1.15))
    for ax, steps in zip(axes, (3, 6, 60)):
        psi, fidelity = digital_cat(displacement, steps)
        w = wigner(psi[G, :90] / np.linalg.norm(psi[G]), x, x)
        ax.imshow(w, origin="lower", extent=(x[0], x[-1]) * 2, cmap=SIGNED, vmin=-1 / np.pi, vmax=1 / np.pi)
        ax.set(title=f"{steps} steps, fidelity {fidelity:.2f}", xlabel="position", xticks=(-4, 0, 4),
               yticks=(-4, 0, 4))
    axes[0].set_ylabel("momentum")
    steps = np.array([3, 4, 6, 8, 12, 20, 30, 45, 60, 100])
    for b, color in ((2.0, TEAL), (3.0, CORAL), (4.0, SLATE)):
        error = [1 - digital_cat(b, s)[1] for s in steps]
        axes[3].loglog(steps, error, label=f"{b**2:.0f} quanta", **dots(color, ms=6))
    axes[3].set(title="Error of the digital cat", xlabel="steps", ylabel="1 - fidelity", ylim=(3e-4, 2))
    axes[3].set_xticks([3, 10, 30, 100], ["3", "10", "30", "100"])
    axes[3].legend(fontsize=9.5)
    return fig


def fock_states():
    """Two ways to prepare a Fock state with the same pulses."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    targets = np.arange(1, 21)
    for error, color in ((0.01, TEAL), (0.03, MUSTARD), (0.05, CORAL)):
        axes[0].plot(targets, [fock_ladder(int(t), error)[1] for t in targets],
                     label=f"{error:.0%} angle error", **dots(color, ms=5))
    axes[0].set(title="Climbing with π-pulses", xlabel="target level", ylabel="fidelity", ylim=(0.8, 1.01),
                xticks=(1, 5, 10, 15, 20))
    axes[0].legend(fontsize=9.5, loc="lower left")
    p = pump(5, 80)
    axes[1].imshow(p[:, :10].T, origin="lower", aspect="auto", cmap=HEAT, norm=LogNorm(1e-3, 1, clip=True),
                   extent=(-0.5, 80.5, -0.5, 9.5))
    axes[1].axhline(5.5, color=INK, ls="--", lw=1.2)
    axes[1].text(79, 5.75, "wall", ha="right")
    axes[1].set(title="Pumping into |5⟩ with a fixed pulse", xlabel="cycles", ylabel="level n")
    cases = (({}, INK, "--", "ideal"), ({"loss": 0.002}, TEAL, "-", "0.2% loss"),
             ({"loss": 0.01}, MUSTARD, "-", "1% loss"),
             ({"loss": 0.002, "angle_error": 0.01}, CORAL, "-", "0.2% loss, 1% angle error"))
    for errors, color, style, label in cases:
        axes[2].plot(pump(5, 500, **errors)[:, 5], color=color, ls=style, label=label)
    axes[2].set(title="Population of |5⟩ with errors", xlabel="cycles", ylabel="population", ylim=(0, 1.05))
    axes[2].legend(fontsize=9.5, loc="lower right")
    return fig


def noise(theta=0.3, steps=100):
    """From a quantum walk to a classical one with a noisy oscillator, and the coupling of real ions."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    k = np.arange(1, steps + 1)
    for gamma, color, label in ((0, CORAL, "no noise"), (0.01, MUSTARD, r"$\gamma=0.01$"),
                                (0.1, TEAL, r"$\gamma=0.1$"), (np.inf, SLATE, "classical walk")):
        p = walk_with_dephasing(fock_state(0, 300), steps, theta, gamma)
        axes[0].loglog(k, mean(p)[1:], color=color, label=label)
    axes[0].loglog(k, (k * theta / 2) ** 2, color=INK, ls=":", lw=1.4, label=r"$(k\theta/2)^2$")
    axes[0].loglog(k, k * theta**2 / 4, color=INK, ls="-.", lw=1.4, label=r"$k\theta^2/4$")
    axes[0].set(title=r"Energy of the walker, $\theta=0.3$", xlabel="steps k", ylabel="mean level")
    axes[0].legend(fontsize=9.5)
    n = np.arange(100)
    for eta, color in ((0.0, INK), (0.05, TEAL), (0.1, MUSTARD), (0.2, CORAL)):
        axes[1].plot(n, lamb_dicke_coupling(eta)(n), color=color,
                     label=rf"$\eta={eta}$" if eta else r"$\sqrt{n+1}$")
    axes[1].axhline(np.pi, color=GREY, ls="--", lw=1.2, label=r"full turn for $\theta=2$")
    axes[1].set(title="Coupling of a real trapped ion", xlabel="level n", ylabel="coupling")
    axes[1].legend(fontsize=9.5)
    return fig


def main():
    use_style()
    FOLDER.mkdir(exist_ok=True)
    for draw in (equal_and_growing_hops, trapping, cat_states, fock_states, noise):
        fig = draw()
        fig.savefig(FOLDER / f"{draw.__name__}.png")
        plt.close(fig)
        print("saved", draw.__name__)


if __name__ == "__main__":
    main()
