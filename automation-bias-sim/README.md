# Simulating Algorithm Appreciation and Aversion in Corporate Advice-Taking

CS 6795 Cognitive Science, Fall 2026 — Georgia Institute of Technology
Author: Yi Lu

## Overview

This repository contains a Monte Carlo agent-based simulation exploring
when corporate decision-makers follow algorithmic (AI) recommendations
versus their own judgment, and how domain expertise, personal involvement,
and task difficulty moderate that reliance. The model is grounded in
automation bias, dual-process reasoning, and metacognitive calibration
(see the project report for full cognitive science framing and citations).

No human-subject data are collected; the model's predicted patterns are
compared qualitatively against findings reported in Alon-Barkat & Busuioc
(2021) and Logg, Minson, & Moore (2019).

## Repository structure

```
automation-bias-sim/
├── README.md
├── src/
│   ├── simulate.py       # core agent-based simulation
│   └── plot_results.py   # generates figures from results/results.csv
└── results/
    ├── results.csv        # output of simulate.py (8 conditions)
    └── plots/
        ├── fig1_uncritical_acceptance.png
        ├── fig2_selective_override.png
        └── fig3_overall_accuracy.png
```

## Setup & execution

Requires Python 3.9+ with `numpy`, `pandas`, and `matplotlib`.

```bash
pip install -r requirements.txt

python src/simulate.py        # runs 8 conditions x 20,000 trials each,
                               # writes results/results.csv
python src/plot_results.py    # generates figures into results/plots/
```

## Model summary

Each trial draws a binary ground truth. Both the AI system and the agent
form a noisy judgment of that truth (AI accuracy degrades with task
difficulty; agent accuracy improves with expertise). An automation-bias
parameter (`gamma`) — increased by AI confidence and task difficulty,
decreased by expertise — determines the probability that the agent
accepts the AI's recommendation without deliberation ("uncritical
acceptance"). Otherwise, the agent deliberates: if the agent's own
judgment conflicts with the AI's and that conflict's perceived severity
exceeds an involvement-modulated threshold, the agent overrides the AI
("selective override"); otherwise it adheres to the AI's recommendation
after verification. See `src/simulate.py` module docstring for full
parameterization and the project report (Section III) for the
cognitive-science rationale behind each design choice.

## Notes

This is a conceptual, proof-of-concept simulation intended to generate
qualitative hypotheses for how automation bias might vary across
expertise, involvement, and task difficulty — not a fitted or validated
model of any real organizational dataset.
