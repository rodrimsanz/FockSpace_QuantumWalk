# Quantum walk on Fock states

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

A quantum walk where the positions are the energy levels of an oscillator: the vibration of a trapped ion, or the light in a cavity. The size of each hop grows with the level, and this makes the walk **nonlinear**. It gets trapped between walls that come from the quantisation of the oscillator, and those walls can be used to prepare quantum states.

![An ordinary quantum walk and the nonlinear one](figures/linear_and_nonlinear.png)

*Same start and same pulses. With equal hops the walker runs away at constant speed. With the hops of a real oscillator it stays below the first wall.*

## The walk

A qubit with states $g$ and $e$ is the coin. Each step has two pulses:

| Pulse | Transition | Model |
|---|---|---|
| red | $\|e,n\rangle \leftrightarrow \|g,n+1\rangle$ | Jaynes-Cummings |
| blue | $\|g,n\rangle \leftrightarrow \|e,n+1\rangle$ | anti-Jaynes-Cummings |

Both rotate the pair by an angle $\theta\sqrt{n+1}$, so the chance to hop from level $n$ is

```math
P_{\mathrm{hop}}(n)=\sin^2\!\left(\frac{\theta\sqrt{n+1}}{2}\right),\qquad
P_{\mathrm{hop}}=0\ \text{ at }\ n_m=\left(\frac{2\pi m}{\theta}\right)^2-1
```

At the levels $n_m$ the pulse is a full turn and nothing crosses. For $\theta=2$ the first wall is at 8.9, between two levels, so it leaks a little: the walker spends 96% of 1800 steps below it. If $\theta$ puts the wall exactly on a level, the confinement is perfect.

![Average population and size of the trap](figures/trapping.png)

## Applications

**Prepare a Fock state.** With pulses tuned to each level, $\theta_n=\pi/\sqrt{n+1}$, every pulse moves the walker up by one level and $n$ pulses prepare $|n\rangle$ (left).

**Pump into a Fock state and hold it.** Put a wall just above $|N\rangle$, reset the qubit to $e$ after every pulse and repeat always the same pulse. The oscillator climbs and stops at $N$. With an energy loss of 0.2% per cycle, $|5\rangle$ stays at 88% for as long as the pump runs. Without the pump less than 1% is left after 500 cycles.

![Preparation of Fock states](figures/fock_states.png)

**Cat states, and the limit of digital simulation.** Many small steps add up to $\sigma_y(a+a^\dagger)$, a force with opposite sign for the two states of the coin, and the oscillator ends in two places at once. With few long pulses the walls come down and the cat never forms. The error falls as the square of the number of steps.

![Wigner functions after 3, 6 and 60 steps](figures/cat_states.png)

*Wigner function of the oscillator when the qubit is found in g, for the same total rotation.*

## Noise and real ions

A fluctuating trap frequency removes the coherence between levels, and the walk turns into a classical one: the mean level grows with $k$ and not with $k^2$. In a real ion the coupling is weaker than $\sqrt{n+1}$ at high levels, by an amount set by the Lamb-Dicke parameter $\eta$, and this moves the walls. `lamb_dicke_coupling(eta)` includes it.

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
print(mean(populations[-1]), walls(2.0))
```

| File | Content |
|---|---|
| `walk.py` | Pulses, walk, dephasing, couplings and observables |
| `applications.py` | Fock-state ladder, pumping, cat states and Wigner function |
| `make_figures.py`, `style.py` | Figures |
| `tests/` | Pulses against the exact Hamiltonians, norm, walls, limits and the first version of the code |

## Limits

- The simulation is exact for a truncated oscillator. The number of levels has to be well above the region that the walker visits.
- Pulses are ideal except for the errors listed above. Heating is included only in the pumping scheme, and spontaneous emission of the qubit is not included.

## About this project

The first version (2023) was a single script with the update rules of the walk and plots of the mean, the variance and the Mandel parameter. This version keeps the same rules, checks them against the Hamiltonians and corrects the labels of the levels: the old script counted them from 2, which changed the mean and the Mandel parameter.

## References

- P. Xue, B. C. Sanders and D. Leibfried, *Quantum walk on a line for a trapped ion*, [arXiv:0904.1451](https://arxiv.org/abs/0904.1451) (2009).
- H. Schmitz et al., *Quantum walk of a trapped ion in phase space*, [Phys. Rev. Lett. 103, 090504](https://doi.org/10.1103/PhysRevLett.103.090504) (2009).
- M. Weidinger, B. T. H. Varcoe, R. Heerlein and H. Walther, *Trapping states in the micromaser*, [Phys. Rev. Lett. 82, 3795](https://doi.org/10.1103/PhysRevLett.82.3795) (1999).
- A. Mezzacapo et al., *Digital quantum Rabi and Dicke models in superconducting circuits*, [Sci. Rep. 4, 7482](https://doi.org/10.1038/srep07482) (2014).
- L. M. Sieberer et al., *Digital quantum simulation, Trotter errors, and quantum chaos of the kicked top*, [npj Quantum Inf. 5, 78](https://doi.org/10.1038/s41534-019-0192-5) (2019).
