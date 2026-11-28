"""
Simulating Algorithm Appreciation and Aversion in Corporate Advice-Taking
CS 6795 Cognitive Science, Fall 2026

Agent-based Monte Carlo simulation of automation bias and dual-process
reasoning in a binary advice-taking task. On each trial, an agent must
decide whether to accept an AI system's recommendation or rely on their
own judgment, under varying levels of expertise, personal involvement in
the decision, and task difficulty (a proxy for cognitive load / time
pressure, per the automation-bias literature's omission-error account).

Model summary
-------------
1. A ground truth (0/1) is drawn for the trial (e.g., "flag this
   transaction as risky: yes/no").
2. The AI system and the agent each independently form a judgment of
   the ground truth, with accuracy shaped by task difficulty (AI) and
   domain expertise (agent). The AI also reports a confidence score,
   which is only loosely tied to its actual correctness -- consistent
   with evidence that automated systems can appear authoritative
   without being reliably accurate (Alon-Barkat & Busuioc, 2021).
3. An automation-bias parameter, gamma, gives the probability that the
   agent accepts the AI's recommendation via fast, low-effort System-1
   processing without verification:

       gamma = clip(GAMMA0 + W_CONF*ai_confidence + W_LOAD*task_difficulty
                     - W_EXP*expertise, 0, 1)

   Cognitive load/time pressure (approximated by task difficulty) and a
   confident-sounding AI both increase gamma; domain expertise decreases
   it, consistent with dual-process accounts in which effortful System-2
   verification is reserved for cases that justify its cost (Gronchi &
   Giovannelli, 2018).
4. With probability gamma, the agent adopts the AI's recommendation
   outright ("uncritical acceptance"). With probability (1 - gamma), the
   agent engages System-2 deliberation: if the agent's own judgment
   disagrees with the AI AND the perceived severity of that conflict
   exceeds an involvement-modulated threshold, the agent overrides the
   AI ("selective override"); otherwise the agent adheres to the AI's
   recommendation after verification.

       threshold = THETA0 * (1 - K_INV * personal_involvement)

   Higher personal involvement lowers the threshold needed to trigger an
   override, reflecting evidence that psychological stake in an outcome
   restores scrutiny of algorithmic advice (Logg, Minson, & Moore, 2019).

Outputs (per condition, aggregated over N Monte Carlo trials)
---------------------------------------------------------------
  - uncritical_acceptance_rate: P(System-1 path taken)
  - uncritical_acceptance_error_rate: error rate conditional on having
    taken the System-1 (blind-acceptance) path
  - selective_override_rate: P(agent overrides AI), over all trials (not conditional on deliberation)
  - overall_accuracy: P(final decision == ground truth)
"""

import itertools
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Fixed model parameters (see report Section III for justification)
# ---------------------------------------------------------------------
N_TRIALS = 20000

AI_ACCURACY_BASE = 0.78       # AI accuracy on an easy task
AI_DIFFICULTY_PENALTY = 0.18  # how much harder tasks degrade AI accuracy
AI_CONF_ALPHA, AI_CONF_BETA = 6, 2  # Beta params -> AI confidence tends high,
                                     # loosely coupled to actual correctness

AGENT_ACCURACY_BASE = 0.52     # a novice agent's own-judgment accuracy
AGENT_EXPERTISE_GAIN = 0.33    # how much expertise improves own judgment

GAMMA0 = 0.15                  # baseline automation-bias probability
W_CONF = 0.35                  # effect of AI confidence on gamma
W_LOAD = 0.30                  # effect of task difficulty/cognitive load on gamma
W_EXP = 0.45                   # effect of expertise on gamma (reduces it)

THETA0 = 0.30                  # baseline conflict threshold for System-2 override
K_INV = 0.55                   # degree to which personal involvement lowers threshold

RNG = np.random.default_rng(6795)


def run_condition(expertise, personal_involvement, task_difficulty, n=N_TRIALS):
    """Run N Monte Carlo trials for one combination of agent/task factors."""
    rng = RNG

    ground_truth = rng.integers(0, 2, size=n)  # 0/1

    # --- AI judgment ---
    ai_accuracy = np.clip(AI_ACCURACY_BASE - AI_DIFFICULTY_PENALTY * task_difficulty, 0.5, 0.99)
    ai_correct = rng.uniform(0, 1, size=n) < ai_accuracy
    ai_recommendation = np.where(ai_correct, ground_truth, 1 - ground_truth)
    ai_confidence = rng.beta(AI_CONF_ALPHA, AI_CONF_BETA, size=n)  # loosely calibrated

    # --- Agent's own judgment ---
    agent_accuracy = np.clip(AGENT_ACCURACY_BASE + AGENT_EXPERTISE_GAIN * expertise, 0.5, 0.99)
    agent_correct = rng.uniform(0, 1, size=n) < agent_accuracy
    agent_judgment = np.where(agent_correct, ground_truth, 1 - ground_truth)

    conflict_flag = (ai_recommendation != agent_judgment)
    perceived_conflict = conflict_flag * rng.uniform(0, 1, size=n)

    # --- Automation-bias parameter (gamma) ---
    gamma = np.clip(
        GAMMA0 + W_CONF * ai_confidence + W_LOAD * task_difficulty - W_EXP * expertise,
        0.0, 1.0,
    )

    # --- Conflict threshold for triggering System-2 override ---
    threshold = THETA0 * (1 - K_INV * personal_involvement)

    u = rng.uniform(0, 1, size=n)
    system1_path = u < gamma                      # uncritical acceptance path
    system2_path = ~system1_path
    overrides = system2_path & (perceived_conflict > threshold)
    adheres_after_check = system2_path & ~overrides

    final_decision = np.where(system1_path | adheres_after_check, ai_recommendation, agent_judgment)
    correct = (final_decision == ground_truth)

    uncritical_acceptance_rate = system1_path.mean()
    uncritical_acceptance_error_rate = (
        1 - correct[system1_path].mean() if system1_path.sum() > 0 else np.nan
    )
    selective_override_rate = overrides.mean()
    overall_accuracy = correct.mean()

    return {
        "uncritical_acceptance_rate": uncritical_acceptance_rate,
        "uncritical_acceptance_error_rate": uncritical_acceptance_error_rate,
        "selective_override_rate": selective_override_rate,
        "overall_accuracy": overall_accuracy,
        "mean_gamma": gamma.mean(),
        "ai_accuracy_condition": ai_accuracy,
        "agent_accuracy_condition": agent_accuracy,
        "conflict_rate": conflict_flag.mean(),
    }


def main():
    levels = {"low": 0.2, "high": 0.8}
    rows = []
    for exp_label, inv_label, diff_label in itertools.product(levels, levels, levels):
        res = run_condition(levels[exp_label], levels[inv_label], levels[diff_label])
        res = {
            "expertise_level": exp_label,
            "involvement_level": inv_label,
            "difficulty_level": diff_label,
            **res,
        }
        rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv("results/results.csv", index=False)
    pd.set_option("display.width", 140)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
