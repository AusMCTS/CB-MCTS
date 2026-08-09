# Adversarial MCTS

Boltzmann-based Exploration for Robust Decentralized Multi-Agent Planning (ICAPS-2026)

This project contains the source code for the environment constructor, planning algorithms, and simulations used for the ICAPS 2026 paper listed above, implemented in the Python programming language. The repository contains several folders:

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

To cite this work: 
```
@inproceedings{nguyen2026boltzmann,
  title={Boltzmann-based Exploration for Robust Decentralized Multi-Agent Planning},
  author={Nguyen, Nhat and Nguyen, Duong and Rizzo, Gianluca and Nguyen, Hung},
  booktitle={Proceedings of the International Conference on Automated Planning and Scheduling},
  volume={36},
  number={1},
  pages={404--408},
  year={2026}
}
```
