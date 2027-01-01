# Arc-Edged Cantilever Beam: Optimization and ML Surrogates

Python optimization of a cantilever beam with circular-arc edges at fixed volume, with machine-learning surrogates trained on about 3,000 optimizer runs to predict the optimal strain energy.

## Problem
A 20 mm wide aluminium beam (E = 70 GPa) is fixed at one end and carries a 1000 N load at the tip. Both edges are circular arcs of radius R, so the depth h(x) grows from the tip to the wall. The volume is fixed (V = b * L * h_avg) and the tip depth must stay at least 10 mm.

- Design variable: the ratio R / L (bounded 14.9 to 60)
- Objective: minimize strain energy U = integral of M^2 / (2EI) dx
- Solver: SciPy SLSQP, with the tip-depth limit as a constraint

## Optimizer result (L = 1000 mm, h_avg = 50 mm)
| | Start (R = 30,000 mm) | Optimized |
|---|---|---|
| Radius R (mm) | 30,000 | 17,102 |
| Strain energy (N.mm) | 7,815.4 | 6,852.6 (-12.3%) |
| Tip depth (mm) | - | 10.98 |

## Surrogate models
The optimizer is run on about 3,000 random cases, with length L drawn from 800 to 1200 mm and mean depth h_avg from 40 to 80 mm. Failed optimizations are dropped. Models predict the optimal strain energy from (L, h_avg).

| Model | Test R2 |
|---|---|
| Random forest | 0.9990 (OOB 0.9987) |
| Bagging | 0.9990 (OOB 0.9987) |
| Gradient boosting (300 trees, depth 5, learning rate 0.05) | 0.9988 |

Check case (1000, 50): optimizer 6,852.6 N.mm, forest 6,892 (0.58% error), bagging 6,891, boosting 6,801 (0.75% error). Shallow boosted trees underfit this smooth response. Deeper trees and a slower learning rate brought the check-case error down from 4.7% to 0.75%.

## Run
```
pip install -r requirements.txt
python cantilever_beam_ML.py
```
The script runs the optimizer about 3,000 times, saves `beam_training_data.csv` and prints the model scores.

## Files
- `cantilever_beam_ML.py`: geometry, optimizer, data generation and surrogates
- `beam_training_data.csv`: data from one run
- `requirements.txt`: packages needed
