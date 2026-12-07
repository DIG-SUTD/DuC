# DuC: Resilient Random-Walk Learning via Duplication and Creation

![Tests](https://github.com/FDI-Group/DuC/actions/workflows/tests.yml/badge.svg?branch=main)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Framework-orange)
![Version](https://img.shields.io/badge/Version-0.1.0-blue)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24918352.svg)](https://doi.org/10.5281/zenodo.24918352)

DuC is a Python research framework for resilient decentralized
random-walk learning in networked systems.

It combines walker duplication and creation to sustain learning
under Pac-Man attacks, where malicious nodes terminate incoming
model-carrying random walkers.

The framework supports the study of learning performance,
population dynamics, model staleness, communication efficiency,
and recovery from walker extinction.

**Authors:** Xingran Chen, Parimal Parag, and Salim El Rouayheb.

## Overview

Random-walk learning provides a communication-efficient approach
to decentralized learning. A model-carrying walker traverses a
communication network and updates its model using local data
at each visited node.

However, the termination of walkers by malicious nodes may lead
to population extinction, bringing the learning process to a halt.

DuC addresses this challenge by combining two complementary
population regulation mechanisms:

- **DIL (Duplicate-if-Late):** duplicates active walkers based on
  local observations of inter-visit times.
- **CIL (Create-if-Late):** creates new walkers from locally cached
  models after prolonged inactivity.
- **DuC (Duplication and Creation):** combines DIL and CIL
  to sustain learning and enable recovery from population
  extinction.

The central design principle of DuC is to use duplication as
the primary mechanism for maintaining the walker population,
while using creation as a backup mechanism for recovering
from extinction.

## Features

- DIL, CIL, and DuC population regulation algorithms.
- Model-carrying random walkers with local learning.
- Model caching and independent walker duplication.
- Pac-Man termination and model poisoning attacks.
- Multiple communication network topologies.
- Synthetic linear regression and MNIST classification.
- Independent control of environment and algorithm randomness.
- Monte Carlo experiments and performance statistics.
- Automated unit and integration tests.

## Installation

Python 3.10 or later is required.

From the root directory of the repository, install DuC using:

```bash
python -m pip install -e .
```

To install the additional dependencies required for the
examples and automated tests:

```bash
python -m pip install -e ".[examples,dev]"
```

Verify the installation:

```python
import duc

print(duc.__version__)
```

## Quick Start

The following example demonstrates decentralized random-walk
learning with DuC on a complete graph under a Pac-Man attack.

```python
import numpy as np
import torch

from duc import (
    create_graph,
    transition_matrix,
    make_well_conditioned_data,
    simulation
)

np.random.seed(42)
torch.manual_seed(42)

# Generate synthetic regression data.
dataset, _ = make_well_conditioned_data(
    n=1000,
    d=10,
    e=0.1
)

# Construct the communication network.
G = create_graph(
    "complete",
    {"n": 20}
)

P = transition_matrix(G)

# Initialize the learning model.
initial_model = torch.zeros(
    10,
    dtype=torch.float64,
    requires_grad=True
)

# Configure DuC.
alg_params = {
    "alg_name": "DuC",
    "Z0": 5,
    "A": 10,
    "q": 1.0,
    "A2": 40,
    "q2": 1.0,
    "alg_init_t": 0,
    "exec_nodes": "all"
}

# Run the simulation.
result = simulation(
    T=100,
    optim=torch.optim.SGD,
    optim_params={"lr": 0.001},
    loss_func=torch.nn.MSELoss(),
    G=G,
    P=P,
    alg_params=alg_params,
    initial_model=initial_model,
    dataset=dataset,
    task="regression",
    batch_size=10,
    num_mal=1,
    zeta=1.0,
    mal_action="eat",
    seed=42,
    algorithm_seed=101,
    progress=True
)

# Access the simulation results.
print("Walker population:", result["Zt"])

print(
    "Final recorded MSE:",
    result["mean_mse_t"][-1]
)

print(
    "Total communication:",
    result["cumulative_communication"][-1]
)
```

## Algorithm Parameters

| Parameter | Description |
|-----------|-------------|
| `alg_name` | Population regulation algorithm: DIL, CIL, or DuC |
| `Z0` | Initial walker population |
| `A` | Duplication threshold |
| `q` | Duplication probability |
| `A2` | Creation threshold, denoted by B in the mathematical formulation |
| `q2` | Creation probability |
| `alg_init_t` | Starting time of population regulation |
| `exec_nodes` | Nodes enabled to execute population regulation |

DIL uses the duplication threshold `A` and probability `q`.

CIL uses the creation threshold `A2` and probability `q2`.

DuC uses both sets of parameters.

## Simulation Parameters

| Parameter | Description |
|-----------|-------------|
| `T` | Simulation time horizon |
| `G` | Communication graph |
| `P` | Random-walk transition matrix |
| `optim` | PyTorch optimizer |
| `optim_params` | Optimizer parameters |
| `loss_func` | Local learning objective |
| `initial_model` | Initial model carried by the walkers |
| `dataset` | Dataset to be partitioned among network nodes |
| `train_loaders` | Optional preassigned local training data loaders |
| `global_dataloader` | Optional global data loader for regression evaluation |
| `test_loader` | Test data loader for classification |
| `task` | Regression or classification |
| `batch_size` | Local training batch size |
| `num_mal` | Number of malicious nodes |
| `zeta` | Walker termination probability |
| `mal_action` | Attack type: none, eat, or poison |
| `mal_init_t` | Starting time of the attack |
| `staleness_type` | System staleness definition |
| `eval_every` | Performance evaluation interval |
| `starting_node` | Optional initial location of the walkers |
| `seed` | Environment initialization seed |
| `algorithm_seed` | Algorithm execution seed |
| `progress` | Whether to display simulation progress |
| `record_loss_history` | Whether to record individual walker loss histories |

## Supported Network Topologies

The framework supports the following communication networks:

- Complete graphs
- Cycle graphs
- Random regular graphs
- Erdős–Rényi graphs
- Two-dimensional torus graphs

For example, a complete graph with 20 nodes can be constructed
using:

```python
from duc import create_graph, transition_matrix

G = create_graph("complete", {"n": 20})

P = transition_matrix(G)
```

The default transition matrix assigns equal transition
probabilities to the neighbors of each node.

## Experiments

Three benchmark experiments are provided to demonstrate the
framework across different learning settings.

### 1. Well-Conditioned Linear Regression

Evaluates decentralized learning on synthetic Gaussian data
with a well-conditioned feature covariance matrix.

Run the experiment:

```bash
python examples/well_conditioned.py
```

Alternatively, run the experiment from Python or Jupyter Notebook:

```python
from examples.well_conditioned import main

results, statistics, budgets = main(
    num_runs=10,
    T=100,
    show_ci=True
)
```

### 2. Ill-Conditioned Linear Regression

Evaluates decentralized learning on synthetic data with a
controlled eigenvalue spectrum and a configurable condition
number.

Run the experiment:

```bash
python examples/ill_conditioned.py
```

Alternatively:

```python
from examples.ill_conditioned import main

results, statistics, budgets = main(
    num_runs=10,
    T=100,
    cond_num=30,
    show_ci=True
)
```

The condition number controls the difficulty of the
underlying regression problem.

### 3. MNIST Classification

Evaluates decentralized neural network training on the MNIST
handwritten digit classification dataset.

The model is a multilayer perceptron with architecture:

```text
Input Layer (784)
       |
Hidden Layer (128)
       |
      ReLU
       |
Output Layer (10)
```

Local learning uses the Adam optimizer and cross-entropy loss.

Run the experiment:

```bash
python examples/mnist.py
```

Alternatively:

```python
from examples.mnist import main

results, statistics, budgets = main(
    num_runs=3,
    T=100,
    train_size=6000,
    test_size=2000,
    eval_every=50,
    long_threshold=400,
    show_ci=True,
    device="cpu"
)
```

The MNIST dataset is automatically downloaded when the
experiment is executed for the first time.

To use the complete MNIST training and test datasets, set
`train_size=None` and `test_size=None`.

The default experiment settings are intended for demonstration
and development. Larger experiments can be configured through
the corresponding main functions.

These examples illustrate the learning framework and its
population regulation mechanisms. Exact reproduction of
published numerical results may require additional
experiment-specific configurations.

## Monte Carlo Experiments

The examples support multiple independent Monte Carlo runs.

Within each run, the competing algorithms share the same
experimental environment, including:

- The communication network.
- The training dataset.
- The local data partition.
- The malicious node locations.
- The initial model.
- The initial walker location and population.

Each algorithm uses a separate random seed for its execution.

Different Monte Carlo runs use different environment and
algorithm seeds.

For example:

```python
from examples.well_conditioned import main

results, statistics, budgets = main(
    num_runs=100,
    T=1000,
    show_ci=True
)
```

Experiments report:

- Sample means.
- Sample standard deviations.
- Standard errors.
- Approximate pointwise 95% confidence intervals.

The confidence intervals characterize Monte Carlo uncertainty
across independent experimental runs.

## Performance Metrics

The framework provides the following performance metrics:

| Metric | Description |
|--------|-------------|
| Walker population | Number of active random walkers |
| System staleness | Average staleness under the selected definition |
| Mean squared error | Average regression error across active walkers |
| Test accuracy | Average classification accuracy across active walkers |
| Cumulative communication | Total number of walker transmissions |
| Extinction probability | Fraction of runs reaching zero recorded active walkers |
| Final extinction probability | Fraction of runs ending with zero active walkers |

### Population Dynamics

Let $Z_t$ denote the number of active walkers at time step $t$.

The walker population captures the interaction between
walker termination, duplication, and creation.

Population extinction occurs when

$$
Z_t = 0.
$$

DIL cannot regenerate walkers after complete extinction,
whereas CIL and DuC can regenerate walkers from available
cached models when the creation conditions are satisfied.

### System Staleness

Two staleness definitions are supported:

- Node-based staleness.
- Active-walker and cached-model staleness.

These metrics characterize the freshness of learning models
in the network under different population regulation
mechanisms.

### Learning Performance

For regression tasks, learning performance is measured using
the mean squared error (MSE).

For classification tasks, learning performance is measured
using test accuracy.

The simulator evaluates the average learning performance
across active walkers.

During walker extinction, the simulator retains the last
recorded learning performance. Such values represent
historical performance rather than the performance of
currently active walkers.

### Communication Cost

Each active walker makes one model transmission per round
in the simulator.

With normalized model size, cumulative communication is
computed as

$$
C(t) = \sum_{\tau=1}^{t} Z_\tau,
$$

where $Z_\tau$ denotes the recorded active walker population
at time step $\tau$.

The initial walker population $Z_0$ is not included in the
cumulative communication cost.

For performance-versus-communication plots, individual runs
are aligned to a common communication-budget grid using
the last available observation within each budget.

## Repository Structure

```text
DuC/
├── src/
│   └── duc/
│       ├── __init__.py
│       ├── algorithms.py
│       ├── network.py
│       ├── data.py
│       ├── walker.py
│       ├── attacks.py
│       ├── metrics.py
│       └── simulator.py
├── examples/
│   ├── well_conditioned.py
│   ├── ill_conditioned.py
│   └── mnist.py
├── tests/
│   ├── test_network.py
│   ├── test_data.py
│   ├── test_walker.py
│   ├── test_attacks.py
│   ├── test_algorithms.py
│   ├── test_metrics.py
│   └── test_simulator.py
├── notebooks/
├── pyproject.toml
├── README.md
├── CITATION.cff
├── LICENSE
└── .gitignore
```

### Core Modules

| Module | Description |
|--------|-------------|
| `algorithms.py` | DIL, CIL, and DuC population regulation algorithms |
| `network.py` | Communication networks and random-walk transition matrices |
| `data.py` | Synthetic regression datasets |
| `walker.py` | Model-carrying random walkers, local learning, and model caching |
| `attacks.py` | Malicious node initialization and adversarial attacks |
| `metrics.py` | Learning, staleness, population, and communication metrics |
| `simulator.py` | Integrated decentralized learning simulation framework |
| `__init__.py` | Public package interfaces |

## Testing

Install the development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run all automated tests:

```bash
python -m pytest tests/ -v
```

Run the population regulation tests:

```bash
python -m pytest tests/test_algorithms.py -v
```

Run the simulator integration tests:

```bash
python -m pytest tests/test_simulator.py -v
```

Run tests related to walker extinction:

```bash
python -m pytest tests/ -k extinction -v
```

The automated tests cover network construction, data
generation, walker operations, adversarial attacks,
population regulation, performance metrics, and simulation
reproducibility.

## Research Scope

DuC is developed as part of research on the foundations
of decentralized intelligence, with an emphasis on
resilient, communication-efficient, and decentralized
learning in networked systems.

The framework facilitates research on:

- Resilient decentralized learning.
- Self-regulated random-walk learning.
- Population dynamics under adversarial constraints.
- Autonomous recovery from walker extinction.
- Communication-learning trade-offs.
- Decentralized information processing.
- Fundamental limits of decentralized learning.

## Citation

If you use DuC in your research, please cite the primary
publication and the related publications as appropriate.

### Primary Publication

X. Chen, P. Parag, and S. El Rouayheb,
[Create, Duplicate, or Be Eaten: Random-Walk Learning vs. the Pac-Man Attack](https://xingranchen.com/publications/Asilomar.pdf),
*Asilomar*, 2026. **[Invited Paper]**

```bibtex
@inproceedings{chen2026duc,
  author    = {Chen, Xingran and Parag, Parimal and El Rouayheb, Salim},
  title     = {Create, Duplicate, or Be Eaten: Random-Walk Learning vs. the {Pac-Man} Attack},
  booktitle = {Asilomar Conference on Signals, Systems, and Computers},
  year      = {2026},
  url       = {https://xingranchen.com/publications/Asilomar.pdf},
  note      = {Invited Paper}
}
```

### Related Publications

X. Chen, P. Parag, R. Bhagat, Z. Liu, and S. El Rouayheb,
[Random Walk Learning and the Pac-Man Attack](https://arxiv.org/abs/2508.05663),
*IEEE ISIT*, 2026.

```bibtex
@inproceedings{chen2026pacman,
  author    = {Chen, Xingran and Parag, Parimal and Bhagat, Rohit and Liu, Zonghong and El Rouayheb, Salim},
  title     = {Random Walk Learning and the {Pac-Man} Attack},
  booktitle = {IEEE International Symposium on Information Theory (ISIT)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2508.05663}
}
```

X. Chen, P. Parag, R. Bhagat, and S. El Rouayheb,
[Self-Creating Random Walks for Decentralized Learning under Pac-Man Attacks](https://arxiv.org/abs/2601.07674),
*IEEE Journal on Selected Areas in Communications (JSAC)*, 2026.

```bibtex
@article{chen2026selfcreating,
  author  = {Chen, Xingran and Parag, Parimal and Bhagat, Rohit and El Rouayheb, Salim},
  title   = {Self-Creating Random Walks for Decentralized Learning under {Pac-Man} Attacks},
  journal = {IEEE Journal on Selected Areas in Communications},
  year    = {2026},
  url     = {https://arxiv.org/abs/2601.07674}
}
```

Additional citation metadata are available in
[CITATION.cff](CITATION.cff).

## Authors

- [Xingran Chen](https://xingranchen.com/)
- Parimal Parag
- Salim El Rouayheb

## License

DuC is released under the MIT License.

See [LICENSE](LICENSE) for details.