# Quantum walk on Fock states

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

A quantum walk where the positions are the energy levels of an oscillator: the vibration of a trapped ion, or the light in a cavity. The chance to hop depends on the level. Where it is zero there is a wall, and the walker gets trapped below it. The same pulses can prepare Fock states and cat states.

These effects are known (see [What was known before](#what-was-known-before)). This repository is a small simulation that puts them together and tests them.

![A walk with equal hops and the walk on an oscillator](figures/equal_and_growing_hops.png)

*Same initial state (level 1, qubit in an equal superposition of g and e) and same pulse angle, θ = 2. With equal hops the walker runs away at constant speed. With the coupling of an oscillator most of it stays below the first wall.*

## The walk

A qubit with states $g$ and $e$ is the coin. Each step has two pulses:

| Pulse | Transition | Model |
|---|---|---|
| red | $\vert e,n\rangle \leftrightarrow \vert g,n+1\rangle$ | Jaynes-Cummings |
| blue | $\vert g,n\rangle \leftrightarrow \vert e,n+1\rangle$ | anti-Jaynes-Cummings |

Both rotate the pair by an angle $\theta\sqrt{n+1}$, so the chance to hop between $n$ and $n+1$ is

```math
P_{\mathrm{hop}}(n)=\sin^2\!\left(\frac{\theta\sqrt{n+1}}{2}\right),\qquad
P_{\mathrm{hop}}=0\ \text{ at }\ n_m=\left(\frac{2\pi m}{\theta}\right)^2-1
```

At the levels $n_m$ the pulse is a full turn and nothing goes up to the next level. If $\theta$ puts the wall exactly on a level, the confinement is perfect. For $\theta=2$ the first wall is at 8.9, between two levels, so it leaks a little: for a walk that starts in level 1, on average 96% of the population is below it from step 200 to step 2000. From level 0 it is 88%.

The wall is in the chance to hop, so a classical random walk with the same chances has it too. Interference matters for the leak. After 5000 steps the classical walk keeps 82% below the wall. The quantum walk does not lose more population in that time: its average stays between 96% and 97%.

![Average population and size of the trap](figures/trapping.png)

## Applications

**Prepare a Fock state.** With pulses tuned to each level, $\theta_n=\pi/\sqrt{n+1}$, every pulse moves the walker up by one level and $n$ pulses take $|g,0\rangle$ to the level $n$ (left).

**Pump into a Fock state and hold it.** Put a wall exactly on the level $N$ with $\theta=2\pi/\sqrt{N+1}$. Reset the qubit to $e$ after every pulse and always repeat the same red pulse. From any level up to $N$ the oscillator climbs and stops at $N$. With an energy loss of 0.2% per cycle, the population of $|5\rangle$ stays at 88%. Without the pump 0.7% is left after 500 cycles.

The pump repairs losses, but it does not bring back what crosses the wall. If the pulse is also 1% too long, the population is 60% after 500 cycles and it keeps falling (right). Heating has the same effect.

![Preparation of Fock states](figures/fock_states.png)

**Cat states, and the error of large steps.** Many small steps add up to the interaction $\sigma_y(a+a^\dagger)$: a force that pushes the oscillator in opposite directions for the two eigenstates of $\sigma_y$. From $|g,0\rangle$ it ends in two coherent states at once, one for each of those qubit states. But the red and the blue pulse do not commute, so this is a digital (Trotter) simulation and long pulses spoil the cat. For a cat with $\bar n$ quanta made in $k$ steps, the first order of the error is

```math
1-F\simeq\frac{1}{k^2}\left(\frac{\bar n^2}{4}+\frac{\bar n}{8}\right)
```

With 9 quanta the fidelity $F$ is 0.99 for 60 steps and 0.02 for 3 steps. In the second case the first wall is at level 9, which is the mean level of the cat.

![Wigner functions after 3, 6 and 60 steps](figures/cat_states.png)

*Wigner function of the oscillator when the qubit is found in g, for the same total rotation, and error against the number of steps.*

## Noise and real ions

A random phase after each pulse, from a trap frequency that fluctuates fast, removes the coherence between levels. With strong noise the walk becomes a classical one. For small pulses that start in $|g,0\rangle$, the mean level after $k$ steps is $(k\theta/2)^2$ without noise and $k\theta^2/4$ in the classical limit.

In a real ion the coupling is weaker than $\sqrt{n+1}$, by an amount set by the Lamb-Dicke parameter $\eta$, and this moves the walls. For $\theta=2$ the first wall goes from 8.9 to 10.0 when $\eta=0.1$. When $\eta=0.2$ the coupling never reaches a full turn and this wall is gone. `lamb_dicke_coupling(eta)` includes the effect.

![Dephasing and Lamb-Dicke coupling](figures/noise.png)

## Run it

```bash
pip install -r requirements.txt
jupyter lab                 # 01_the_walk.ipynb, 02_applications.ipynb
python make_figures.py      # redraw the figures

pip install -r requirements-dev.txt
pytest
```

```python
from walk import fock_state, mean, walk, walls

state = fock_state(1, levels=200, qubit=(1.0, 1.0))   # (|g> + |e>)|1> / sqrt(2)
final, populations = walk(state, steps=100, theta=2.0)
print(mean(populations[-1]), walls(2.0))              # 2.68 [ 8.87 38.48 87.83]
```

| File | Content |
|---|---|
| `walk.py` | Pulses, walk, dephasing, couplings and observables |
| `applications.py` | Fock-state ladder, pumping, cat states and Wigner function |
| `make_figures.py`, `style.py` | Figures |
| `tests/` | Pulses against the exact Hamiltonians, walls, limits, pump against the master equation, and the first version of the code |

## Limits

- The oscillator is truncated. The number of levels has to be well above the region that the walker visits.
- Each pulse drives only its own transition. Off-resonant excitation of the other transitions is not included.
- The qubit has no decay and no dephasing, and its reset is perfect. Loss and heating are included only in the pump.
- The noise model uses a new random phase after every pulse. A slow drift of the frequency would act in a different way.
- `walls` and `trapping_angle` use the $\sqrt{n+1}$ coupling. For a real ion they are only a first estimate.

## What was known before

- **Walks on Fock states.** Di, Hillery and Zubairy [1] proposed a walk where the position is the number of photons, with a hop that does not depend on the level. The closest work found is Xia et al. [2]: a Jaynes-Cummings walk on the Fock states where the hops depend on the level, with a reset of the qubit and a trapping condition to prepare Fock states. The pump of this repository is the same idea. Other walks with ions move in position or in phase space and not on the levels [3, 4], and [3] already uses the growth of the mean level, quadratic or linear, to tell a quantum walk from a random one.
- **Walls.** They are the trapping states of the micromaser, predicted in the 1980s [5, 6] and observed in 1999 [7].
- **Fock states and cat states of an ion.** Both were made with laser pulses in 1996 [8, 9].
- **Coupling beyond the Lamb-Dicke limit.** The formula in the code is Eq. (18) of [10]. The levels where this coupling vanishes also block the motion along the ladder, and [11] proposes to use them to prepare Fock states.
- **Red and blue pulses together.** They are a digital simulation of the quantum Rabi model [12], here without the energies of the qubit and the oscillator. The error of large steps in digital simulations is studied in [13].

## About this project

The first version (2023) was a single script with the update rules of the walk and plots of the mean, the variance and the Mandel parameter. This version keeps the same rules and checks them against the Hamiltonians. It also corrects the averages: the old script added 2 to every level, so its mean was 2 too high and its Mandel parameter was wrong.

## References

1. T. Di, M. Hillery and M. S. Zubairy, *Cavity QED-based quantum walk*, [Phys. Rev. A 70, 032304](https://doi.org/10.1103/PhysRevA.70.032304) (2004).
2. K. Xia, G. K. Brennen, D. Ellinas and J. Twamley, *Deterministic generation of an on-demand Fock state*, [Opt. Express 20, 27198](https://doi.org/10.1364/OE.20.027198) (2012), [arXiv:1209.0858](https://arxiv.org/abs/1209.0858).
3. P. Xue, B. C. Sanders and D. Leibfried, *Quantum walk on a line for a trapped ion*, [Phys. Rev. Lett. 103, 183602](https://doi.org/10.1103/PhysRevLett.103.183602) (2009), [arXiv:0904.1451](https://arxiv.org/abs/0904.1451).
4. H. Schmitz et al., *Quantum walk of a trapped ion in phase space*, [Phys. Rev. Lett. 103, 090504](https://doi.org/10.1103/PhysRevLett.103.090504) (2009).
5. P. Filipowicz, J. Javanainen and P. Meystre, *Quantum and semiclassical steady states of a kicked cavity mode*, [J. Opt. Soc. Am. B 3, 906](https://doi.org/10.1364/JOSAB.3.000906) (1986).
6. P. Meystre, G. Rempe and H. Walther, *Very-low-temperature behavior of a micromaser*, [Opt. Lett. 13, 1078](https://doi.org/10.1364/OL.13.001078) (1988).
7. M. Weidinger, B. T. H. Varcoe, R. Heerlein and H. Walther, *Trapping states in the micromaser*, [Phys. Rev. Lett. 82, 3795](https://doi.org/10.1103/PhysRevLett.82.3795) (1999).
8. D. M. Meekhof, C. Monroe, B. E. King, W. M. Itano and D. J. Wineland, *Generation of nonclassical motional states of a trapped atom*, [Phys. Rev. Lett. 76, 1796](https://doi.org/10.1103/PhysRevLett.76.1796) (1996).
9. C. Monroe, D. M. Meekhof, B. E. King and D. J. Wineland, *A "Schrödinger cat" superposition state of an atom*, [Science 272, 1131](https://doi.org/10.1126/science.272.5265.1131) (1996).
10. D. J. Wineland et al., *Experimental issues in coherent quantum-state manipulation of trapped atomic ions*, [J. Res. Natl. Inst. Stand. Technol. 103, 259](https://doi.org/10.6028/jres.103.019) (1998), [arXiv:quant-ph/9710025](https://arxiv.org/abs/quant-ph/9710025).
11. X.-H. Cheng et al., *Nonlinear quantum Rabi model in trapped ions*, [Phys. Rev. A 97, 023624](https://doi.org/10.1103/PhysRevA.97.023624) (2018), [arXiv:1709.07378](https://arxiv.org/abs/1709.07378).
12. A. Mezzacapo et al., *Digital quantum Rabi and Dicke models in superconducting circuits*, [Sci. Rep. 4, 7482](https://doi.org/10.1038/srep07482) (2014).
13. L. M. Sieberer et al., *Digital quantum simulation, Trotter errors, and quantum chaos of the kicked top*, [npj Quantum Inf. 5, 78](https://doi.org/10.1038/s41534-019-0192-5) (2019).
