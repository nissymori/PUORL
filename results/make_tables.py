"""Tables of scores.csv and classifier.csv, written to tables.md. usage: python results/make_tables.py

Normalized return: mean over the 10 seeds ± 95% confidence interval t(0.975, 9) * s / sqrt(10) (s: standard deviation,
ddof=1). The best mean among the methods other than Oracle is in bold. PU classifier: test accuracy (%), mean over the
5 seeds ± standard deviation (ddof=1). Numbers are rounded half up: 1 decimal for the returns, 2 for the classifier
accuracy.
"""

import csv
import os
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
T_975_DF9 = 2.2621571627409915  # scipy.stats.t.ppf(0.975, 9)
METHODS = {"only_p": "OLP", "sharing_all": "Sharing-All", "dara": "DARA", "igdf": "IGDF", "pu": "Ours", "oracle": "Oracle"}
SHIFTS = {"body_mass": "Body mass shift", "mixture": "Mixture shift", "halfcheetah_vs_walker2d": "Entire body shift"}
ENVS = {"hopper": "Hopper", "halfcheetah": "HalfCheetah", "walker2d": "Walker2d"}
QUALITIES = {"medium_expert": "ME", "medium": "M", "random": "R"}
SETTINGS = [("medium_expert", "random"), ("medium_expert", "medium_expert"), ("medium", "medium"), ("medium", "random")]


def half_up(x: float, decimals: int) -> str:
    return str(Decimal(f"{x:.10f}").quantize(Decimal(10) ** -decimals, rounding=ROUND_HALF_UP))


def rows(shift):
    envs = ["halfcheetah"] if shift == "halfcheetah_vs_walker2d" else list(ENVS)
    settings = SETTINGS[:2] if shift == "halfcheetah_vs_walker2d" else SETTINGS
    return [(env, pq, nq) for env in envs for pq, nq in settings]


def return_tables() -> list:
    runs = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(DIR, "scores.csv"))):
        key = (r["algorithm"], r["method"], r["shift"], r["env"], r["positive_data_quality"],
               r["negative_data_quality"], r["labeled_ratio"])
        runs[key].append(float(r["normalized_return"]))
    lines = []
    for algorithm, labeled_ratio in [("td3bc", "0.01"), ("td3bc", "0.03"), ("iql", "0.01")]:
        name = {"td3bc": "TD3+BC", "iql": "IQL"}[algorithm]
        for shift, title in SHIFTS.items():
            lines += [f"## {name}, {title}, labeled ratio {labeled_ratio}", "",
                      "| Env | Data | " + " | ".join(METHODS.values()) + " |", "|---" * (len(METHODS) + 2) + "|"]
            for env, pq, nq in rows(shift):
                cells = {}
                for method in METHODS:
                    if method == "oracle":  # trained on the target-domain data only
                        x = np.array(runs[(algorithm, method, "", env, pq, "", "")])
                    else:
                        x = np.array(runs[(algorithm, method, shift, env, pq, nq, labeled_ratio)])
                    assert len(x) == 10
                    ci = T_975_DF9 * x.std(ddof=1) / np.sqrt(len(x))
                    cells[method] = (half_up(x.mean(), 1), half_up(ci, 1))
                best = max(Decimal(cells[m][0]) for m in METHODS if m != "oracle")
                row = [f"**{m} ± {c}**" if Decimal(m) == best and method != "oracle" else f"{m} ± {c}"
                       for method, (m, c) in cells.items()]
                lines.append(f"| {ENVS[env]} | {QUALITIES[pq]}/{QUALITIES[nq]} | " + " | ".join(row) + " |")
            lines.append("")
    return lines


def classifier_table() -> list:
    accuracy = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(DIR, "classifier.csv"))):
        accuracy[(r["shift"], r["env"], r["positive_data_quality"], r["negative_data_quality"],
                  r["labeled_ratio"])].append(float(r["test_accuracy"]))
    lines = ["## PU classifier, test accuracy (%)", "", "| Shift | Env | Data | Labeled ratio 0.01 | 0.03 |",
             "|---|---|---|---|---|"]
    for shift, title in SHIFTS.items():
        envs = ["halfcheetah"] if shift == "halfcheetah_vs_walker2d" else list(ENVS)
        for env in envs:
            for pq, nq in SETTINGS:
                values = []
                for lr in ("0.01", "0.03"):
                    x = np.array(accuracy[(shift, env, pq, nq, lr)])
                    assert len(x) == 5
                    values.append(f"{half_up(x.mean(), 2)} ± {half_up(x.std(ddof=1), 2)}")
                lines.append(f"| {title.replace(' shift', '')} | {ENVS[env]} | {QUALITIES[pq]}/{QUALITIES[nq]} | "
                             + " | ".join(values) + " |")
    return lines + [""]


if __name__ == "__main__":
    lines = ["# Results", "", "Normalized return at the end of training (mean ± 95% confidence interval over 10 seeds).",
             "Data: target-domain / source-domain data quality (ME: medium-expert, M: medium, R: random).", ""]
    with open(os.path.join(DIR, "tables.md"), "w") as f:
        f.write("\n".join(lines + return_tables() + classifier_table()))
    print(f"wrote {os.path.join(DIR, 'tables.md')}")
