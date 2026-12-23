# RCT Power Calculation & Attrition Simulation (`rct-power-sim-edtech`)

Reproducible Python simulation estimating **statistical power**, **Minimum Detectable Effects (MDE)**, and **required sample sizes** for a cluster-randomized controlled trial (cRCT) evaluating **SomaPlay**—a bilingual (English/Kiswahili) language-development game for children aged 4–6 in Nairobi ECDE centers/schools.

---

## Overview

In education and early-childhood evaluations, randomizing at the **school or classroom level** (rather than the individual child) prevents spillover—but introduces intracluster correlation (`ICC`). This repository models the trade-offs between:

- **Cluster size** ($m = 10$ or $15$ children per school)
- **Intracluster correlation coefficient** ($\text{ICC} \in \{0.02, 0.05, 0.10, 0.15\}$)
- **Attrition rates** ($0\%$, $10\%$, $15\%$, $20\%$)
- **Fixed pilot/scale budgets** ($10$, $20$, or $30$ total schools)

---

## Methodology

Assuming a two-sided $\alpha = 0.05$, **80% statistical power**, and equal 1:1 allocation across treatment and control arms:

$$\text{DEFF} = 1 + (m - 1) \times \text{ICC}$$

Where $m$ is the number of children per cluster (school) and $\text{DEFF}$ is the Design Effect inflating the required individual-RCT sample size. Attrition adjustments are applied by dividing the baseline sample size by $(1 - \text{attrition})$.

---

## Repository Structure

```text
rct-power-sim-edtech/
├── power_sim_somaplay.py              # Main simulation & plotting script
├── sample_size_attrition_table.csv    # Output sensitivity table (MDE = 0.40 SD)
├── somaplay_rct_power_curves.png      # Power curves by ICC & attrition
└── README.md