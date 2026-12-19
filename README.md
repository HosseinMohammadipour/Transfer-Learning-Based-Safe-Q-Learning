# Transfer Learning-Based Safe Q-Learning

Python implementation of TL-SQL from:

Chen, Zhu, Song, Zhao & Gong (2027). *Transfer learning-based safe Q-learning for discrete-time nonlinear systems with asymmetric state constraints.* Neural Networks, 206, 109685.  
DOI: [10.1016/j.neunet.2026.109685](https://doi.org/10.1016/j.neunet.2026.109685)

The code learns an optimal policy on an unconstrained source system with Q-learning, then transfers that policy to a target system with asymmetric state constraints through the revived state and input maps.

## Contributor

- [HosseinMohammadipour](https://github.com/HosseinMohammadipour)

## Algorithm overview

TL-SQL has two stages:

1. **Source learning.** Collect data from the unconstrained plant, identify the dynamics with a model network, and train a critic and an actor by iterative Q-learning.
2. **Safe transfer.** Map the constrained target state back to the source coordinates, evaluate the frozen source policy, and convert the virtual action into a real target input with the revived transformation.

The source policy is not retrained when the constraint bounds change. Only the transformation limits are updated.

## Files

- `nn.py`: one-hidden-layer tanh networks for the model, critic, and actor
- `systems.py`: Example 1 nonlinear plant and Example 2 4WS vehicle
- `transform.py`: asymmetric state map and revived input transformation
- `algorithm.py`: TL-SQL training and policy transfer
- `run_experiments.py`: simulations for both paper examples
- `results/`: simulation metrics and figures
- `report/`: Phase 2 related-work report

## Neural networks (`nn.py`)

All three networks are one-hidden-layer MLPs with `tanh` activation, matching the paper.

| Network | Role | Input | Output |
|---|---|---|---|
| MNN | plant model | state and action | next state |
| CNN | critic / Q-function | state and action | scalar Q value |
| ANN | actor / policy | state | action |

Training uses mean-squared error and Adam. Targets are standardized before fitting so that the Q and state scales stay numerically stable. Input Jacobians are available for greedy action updates.

The actor is trained without bias terms so that the policy is near zero at the origin, which is consistent with the paper's stability setting.

## Plants (`systems.py`)

Both examples are discrete-time input-affine systems:

```text
x(k+1) = f(x(k)) + g(x(k)) u(k)
```

- **Example 1:** 3-state nonlinear plant with 3 inputs
- **Example 2:** four-wheel-steering vehicle with states `(beta, r)` and the Table 1 parameters from the paper

`example*_step` advances the plant by one sample. `example*_fg` returns `f` and `g` separately so that the revived input map can solve for `u`.

## Source Q-learning (`algorithm.py`)

### Data collection

`collect_dataset` samples states and actions uniformly and records the true next state from the plant. No constraint is applied in this stage. Learning is performed on the free source system.

### Model identification

`train_model` fits the MNN so that `(zeta, v)` predicts the next source state. After that, policy iteration uses the learned model rather than the exact plant. `model_g` approximates the input matrix `g` by differentiating the MNN with respect to the action.

### Utility and Bellman update

The one-step cost is quadratic:

```text
U(zeta, v) = zeta^T Q zeta + v^T R v
```

Each policy-iteration step:

1. Freeze the previous actor.
2. For every sampled state, search for a greedy action that reduces `U(zeta, v) + Q(zeta_next, pi(zeta_next))`.
3. Build the Bellman target `Q_target = U + Q_next`.
4. Fit the actor to the greedy actions.
5. Fit the critic to the Q targets.

The greedy action is obtained by a short gradient descent, not by a grid search. The action gradient is approximately `2 R v + g^T dQ/dzeta_next`. The weak dependence of the next policy on the current action is ignored, which is the usual actor-critic approximation in ADP.

Iteration stops when the mean absolute change in Q falls below `chi`, or when `max_iter` is reached. The result is a source policy `pi(zeta)` for the unconstrained plant.

## Asymmetric state map (`transform.py`)

On the target system, selected states must stay inside an open asymmetric interval:

```text
c_min < x_i < c_max,    c_min != -c_max
```

`theta_scalar` maps a free source coordinate `zeta` into that interval. `theta_inv_scalar` maps a safe target coordinate back to the source space. Any real `zeta` is sent to a feasible `x`, so a controller that acts in source coordinates keeps the constrained state inside the safe set.

The factor `b` sets the slope of the map. Only the indices listed in `constraints` are transformed. Unconstrained states are left unchanged.

## Revived input transformation

A source action cannot be applied directly to the target plant, because the two closed-loop maps are different. `revived_input` constructs a target input `u` so that one target step matches the image of one source step:

1. Convert `zeta` to `x = Theta(zeta)`.
2. Take one source step: `zeta_next = f(zeta) + g(zeta) v`.
3. Form the desired target successor: `x_next = Theta(zeta_next)`.
4. Solve `f(x) + g(x) u = x_next` for `u`.

The linear solve uses an SVD factorization with adaptive damping when `g` is poorly conditioned.

In closed loop, the source policy produces the virtual action `v`, and the revived map converts it into the safe target input `u`.

## Policy transfer

`rollout_transfer` is the target-system control loop:

1. Map the measured state `x` to `zeta = Theta^{-1}(x)`.
2. Evaluate the frozen source policy: `v = pi(zeta)`.
3. Revive `v` into the real input `u`.
4. Advance the target plant with `u`.

`rollout_direct_source_on_target` applies the source policy to the target plant with no transformation. That baseline can leave the safe set and is used for comparison.

## Experiments (`run_experiments.py`)

For each example the script:

1. Collects source data
2. Trains the model and the source policy
3. Plots the unconstrained closed loop
4. Compares direct transfer against TL-SQL on the constrained plant
5. Writes metrics and figures to `results/`

Constraint sets used in the code:

- Example 1: `x2` in `(-0.7, 0.65)`
- Example 2: sideslip `beta` in `(-6 deg, 6.5 deg)`

Example 2 also sweeps the adjustable factor `b` and changes the constraint bounds online while the source policy stays frozen.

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
