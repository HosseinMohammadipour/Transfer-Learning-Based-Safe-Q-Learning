# Transfer Learning-Based Safe Q-Learning

Python implementation of TL-SQL from:

Chen, Zhu, Song, Zhao & Gong (2027). *Transfer learning-based safe Q-learning for discrete-time nonlinear systems with asymmetric state constraints.* Neural Networks, 206, 109685.  
DOI: [10.1016/j.neunet.2026.109685](https://doi.org/10.1016/j.neunet.2026.109685)

The code trains an unconstrained source policy with Q-learning, then transfers it to a constrained target system through the revived state/input maps.

## Files

- `nn.py`: one-hidden-layer tanh networks for the model, critic, and actor
- `systems.py`: Example 1 nonlinear plant and Example 2 4WS vehicle
- `transform.py`: asymmetric state map and revived input transformation
- `algorithm.py`: TL-SQL training and policy transfer
- `run_experiments.py`: simulations for both paper examples
- `results/`: simulation metrics and figures
- `report/`: Phase 2 related-work report

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python run_experiments.py
```

Figures and metrics are written to `results/`.
