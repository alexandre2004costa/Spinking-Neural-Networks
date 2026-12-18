# Spiking Neural Networks for Control

**Evolving spiking neural networks with NEAT to balance poles, climb hills and swing up pendulums, and measuring how they compare with regular neural networks.**

<p align="center">
  <img src="docs/media/hero.gif" width="800" alt="Evolved spiking networks controlling CartPole, MountainCar, Pendulum and LunarLander">
</p>

## About

This was my **bachelor's capstone project** at FEUP (University of Porto), done solo in **2025**.

Spiking neural networks (SNNs) are closer to how biological neurons work: neurons don't output a number every step. They accumulate input current and fire discrete spikes. They are interesting for low-power neuromorphic hardware, but hard to train because spikes aren't differentiable.

This project trains them without gradients. I built a **rate-coded network of Izhikevich neurons** on top of `neat-python`, and **NEAT** evolves both the network topology and the parameters of every neuron. Each genome also carries its own **spike-encoding parameters**, so evolution decides how sensor values become spike trains. The same experiments were run with standard NEAT feed-forward networks (ANNs) as a baseline, 30 independent runs per configuration.

The full write-up is in the [project report (PDF)](docs/report.pdf).

## What it does

- **5 control tasks:** CartPole (own physics, discrete push), CartPole with continuous force, MountainCar, Pendulum and LunarLander (Gymnasium).
- **SNN and ANN version for each task**, each with its own NEAT configuration. Population sizes differ on some tasks (MountainCar uses 20 for the SNN and 100 for the ANN), so generation counts aren't a like-for-like measure of effort.
- **Statistics harness** (`stats.py`, `run_stats.py`): repeats evolution 30 times and records success rate, generations, learning time, time per decision, network size and the evolved encoding parameters. Summaries are in [`results/`](results/).
- **Live viewer:** after training, most scripts open a pygame or Gymnasium window showing the best network controlling the task.

## Gallery

<table>
  <tr>
    <td><img src="docs/media/screenshots/01-cartpole.png" width="260" alt="CartPole"></td>
    <td><img src="docs/media/screenshots/02-cartpole-continuous.png" width="260" alt="CartPole with continuous force"></td>
    <td><img src="docs/media/screenshots/03-mountain-car.png" width="260" alt="MountainCar"></td>
  </tr>
  <tr>
    <td align="center">CartPole</td><td align="center">CartPole (continuous force)</td><td align="center">MountainCar</td>
  </tr>
  <tr>
    <td><img src="docs/media/screenshots/04-pendulum.png" width="260" alt="Pendulum"></td>
    <td><img src="docs/media/screenshots/05-lunar-lander.png" width="260" alt="LunarLander"></td>
    <td><img src="docs/media/diagrams/snn-pipeline.png" width="260" alt="SNN control pipeline"></td>
  </tr>
  <tr>
    <td align="center">Pendulum</td><td align="center">LunarLander (not solved)</td><td align="center">Pipeline</td>
  </tr>
</table>

Short clips of each trained network are in [`docs/media/clips/`](docs/media/clips/). The media was recorded by re-running the original code, and each caption shows how many generations that network needed.

## Results

<p align="center">
  <img src="docs/media/diagrams/results-snn-vs-ann.png" width="900" alt="SNN vs ANN: success rate, generations and time per decision">
</p>

Means over 30 independent runs (from [`results/`](results/)):

| Task | Success ANN / SNN | Generations ANN / SNN | Time per decision ANN / SNN | Learning time ANN / SNN |
|---|---|---|---|---|
| CartPole | 100% / 100% | 3.2 / 15.2 | 1.8 µs / 18.9 µs | 1.2 s / 6.9 s |
| CartPole (continuous) | 0% / 0% | 250 / 250 (cap) | 4.8 µs / 169 µs | 7.0 s / 64.8 s |
| MountainCar | 100% / 100% | 11.6 / 6.0 | 5.7 µs / 286 µs | 3.1 s / 5.3 s |
| Pendulum | 33% / 57% | 59.7 / 33.4 | 5.9 µs / 291 µs | 29.7 s / 69.3 s |

What this shows:

- **The SNN solved everything the ANN solved**, and did better on the hardest task: Pendulum swing-up succeeded in 57% of runs against 33%, in about half the generations. It also needed fewer generations on MountainCar.
- **It is much slower to run on a regular CPU.** Each decision simulates the spiking network for several time steps in pure Python, so it is 10 to 50 times slower per action. This is the cost spiking hardware is meant to remove.
- **LunarLander was exploratory** and isn't part of the 30-run statistics. In a re-run, the best SNN after 100 generations averaged about −50 return, far from the +200 "solved" score. It flies and touches down, but doesn't land reliably.
- **Continuous CartPole was not solved** by either network within 250 generations (the target was balancing for 5000 steps). The best runs reached about 3700 (ANN) and 4850 (SNN) steps.

## Tech stack and technical highlights

**Python · neat-python 0.92 · Gymnasium (Box2D) · pygame · NumPy**

- **Rate-coded Izhikevich network** (`rate_iznn.py`): it extends `neat.iznn.IZNN`. Each normalized input value `v` fires `v · steps` spikes, evenly spaced over a simulation window. Spikes propagate through the evolved connections, and the network's output is each output neuron's spike count in that window.
- **Evolved encoding** (`*/customIzGenome.py`): a custom NEAT genome that also mutates and crosses over the number of simulation steps, input current scaling and offset, and a background current (plus a sigmoid gain for continuous outputs). Evolution tunes how the network "hears" the world along with the network itself.
- **Three decoding schemes:** argmax over output spike counts (MountainCar, LunarLander), a fire/no-fire threshold (CartPole), and a sigmoid over the output's weighted input that gives a continuous force (`rate_iznn_cont.py`, used for continuous CartPole and Pendulum).
- **Own CartPole physics** (`cartPole.py`): the classic cart-pole equations integrated at 50 Hz, with a pygame renderer, used for both the discrete and continuous versions.
- **Parallel evaluation:** genomes are evaluated on all CPU cores with `neat.ParallelEvaluator`. Gymnasium tasks average fitness over several episodes (5, or 10 for the Pendulum ANN).

## Architecture

<p align="center">
  <img src="docs/media/diagrams/snn-pipeline.png" width="850" alt="Environment, spike encoding, RateIZNN, decoding, action; NEAT evolves the network and encoding parameters">
</p>

```
├── rate_iznn.py           # rate-coded Izhikevich network (spike-count outputs)
├── rate_iznn_cont.py      # variant with a continuous output
├── cartPole.py            # CartPole physics + pygame drawing
├── stats.py               # RLStatsCollector + run_stats (repeat N runs, write CSV)
├── run_stats.py           # entry point for the 30-run experiments
├── cart/  cartCont/  mountain_car/  pendulum/  lunar/
│   ├── *Snn.py            # SNN experiment: fitness, training, viewer, stats
│   ├── *Ann.py            # NEAT feed-forward baseline
│   ├── *_config*.txt      # NEAT configurations
│   └── customIzGenome.py  # genome with evolved encoding parameters
├── results/               # 30-run summaries (CSV) + spreadsheet
└── docs/                  # report, media, portfolio metadata
```

## Build and run

Tested on macOS with **Python 3.12**. Use `neat-python 0.92`: version 2.0 rejects these config files. pygame doesn't build on very new Python versions such as 3.15 yet.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the scripts **as modules from the repo root**, because they import shared files such as `rate_iznn.py` and `cartPole.py`:

```bash
python -m cart.cartSnn             # evolve an SNN for CartPole, then watch the winner
python -m pendulum.pendulumSnn     # Pendulum (SNN), then watch the winner
python -m pendulum.pendulumAnn     # Pendulum (ANN baseline)
python -m cartCont.cartSnn         # CartPole with continuous force (training only)
python -m lunar.lunarSnn           # LunarLander (training only)
python run_stats.py                # 30-run statistics; edit the file to choose experiments
```

The scripts were left as they were last used for experiments, so a few need a small edit in their `__main__` block:

- `cart/cartAnn.py`, `mountain_car/carSnn.py` and `mountain_car/carAnn.py`: the `run(...)` call is commented out. Uncomment it.
- `cartCont/cartSnn.py` and `lunar/lunarSnn.py`: training works, but the call that opens the viewer after training is commented out.

A single training run takes from a few seconds (CartPole, MountainCar) to several minutes (LunarLander), and a slow Pendulum run can take 20 minutes.

## Credits

Solo project by **Alexandre Costa**: research, design, implementation, experiments and report. Bachelor's capstone project, FEUP, 2025.

Built on [neat-python](https://github.com/CodeReclaimers/neat-python) and [Gymnasium](https://gymnasium.farama.org/).

## Links

- [Project report (PDF)](docs/report.pdf)
- [Results (CSV + spreadsheet)](results/)
