# Adversarial MCTS

This repository contains the source code for the environment constructors, planning algorithms, and simulations used for decentralised MCTS research, implemented in the Python programming language. The repository contains several folders:

- `algos`: standard tree search algorithm implementations,
- `envs`: different environment constructors,
- `agent`: generic agent classes implementation, can be extended to other applications:
    - `agents/algos/`: abstract class implementations for decentralised tree search agent,
    - `agents/graphs/`: abstract agent class implementations for graph-based problems,
    - `agents/gridworlds/`: abstract agent class implementations for grid world problems,

## Installation
Use the package manager [pip](https://pip.pypa.io/en/stable/) to install requirements libraries.
```bash
pip install -r requirements.txt
```

Or use the [conda](https://docs.conda.io/projects/conda/en/stable/) to create a testing environment.
```bash
conda create --name <env> --file requirements.txt
```
