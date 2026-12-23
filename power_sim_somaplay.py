import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

alpha = 0.05
power_target = 0.80

def design_effect(m, icc):
    return 1 + (m - 1) * icc

def required_clusters_per_arm(mde, m, icc, alpha=0.05, power=0.80):
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    deff = design_effect(m, icc)
    n_per_arm_ind = 2 * ((za + zb) ** 2) / (mde ** 2)
    clusters_per_arm = int(np.ceil((n_per_arm_ind * deff) / m))
    return clusters_per_arm, clusters_per_arm * m, round(deff, 2)

def calc_mde(total_clusters, m, icc, attrition=0.0, alpha=0.05, power=0.80):
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    m_eff = m * (1 - attrition)
    deff = design_effect(m_eff, icc)
    n_arm_eff = (total_clusters / 2) * m_eff
    return round((za + zb) * np.sqrt((2 * deff) / n_arm_eff), 3)

def calc_power(mde, k_arm, m, icc, attrition=0.0, alpha=0.05):
    za = stats.norm.ppf(1 - alpha / 2)
    m_eff = m * (1 - attrition)
    deff = design_effect(m_eff, icc)
    se = np.sqrt((2 * deff) / (k_arm * m_eff))
    return stats.norm.cdf(mde / se - za)

# --- 1. Sample Size & Attrition Table (MDE = 0.40 SD) ---
rows = []
for m in [10, 15]:
    for icc in [0.05, 0.10, 0.15]:
        k_arm, n_arm, deff = required_clusters_per_arm(0.40, m, icc, alpha, power_target)
        n_base = n_arm * 2
        rows.append({
            "Cluster Size (m)": m, "ICC": icc, "DEFF": deff,
            "Schools/Arm": k_arm, "Total Schools": k_arm * 2,
            "Baseline N": n_base,
            "N (10% att)": int(np.ceil(n_base / 0.90)),
            "N (15% att)": int(np.ceil(n_base / 0.85)),
            "N (20% att)": int(np.ceil(n_base / 0.80)),
        })
df_sens = pd.DataFrame(rows)
df_sens.to_csv("sample_size_attrition_table.csv", index=False)
print("=== Sample Size & Attrition Sensitivity Table ===")
print(df_sens.to_string(index=False))

# --- 2. Power Curves Visualization ---
mde_grid = np.linspace(0.15, 0.75, 200)
total_k, m = 20, 15
k_arm = total_k / 2

plt.figure(figsize=(10, 5.5))

plt.subplot(1, 2, 1)
for icc, color in [(0.02, "#2E86AB"), (0.05, "#1F3864"), (0.10, "#E07A5F"), (0.15, "#C0392B")]:
    plt.plot(mde_grid, calc_power(mde_grid, k_arm, m, icc, attrition=0.10), label=f"ICC = {icc:.2f}", color=color, linewidth=2.2)
plt.axhline(0.80, color="gray", linestyle="--", linewidth=1.2, label="80% Power Target")
plt.title("Power Curves by ICC\n(20 Schools, 15 Children/School, 10% Attrition)", fontsize=10.5, fontweight="bold")
plt.xlabel("Minimum Detectable Effect (Cohen's d)")
plt.ylabel("Statistical Power (1 - β)")
plt.ylim(0.1, 1.02)
plt.legend(fontsize=8.5)
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
for att, ls, color in [(0.0, "-", "#1F3864"), (0.10, "--", "#2E86AB"), (0.15, "-.", "#E07A5F"), (0.20, ":", "#C0392B")]:
    plt.plot(mde_grid, calc_power(mde_grid, k_arm, m, icc=0.10, attrition=att), linestyle=ls, color=color, linewidth=2.2, label=f"{int(att*100)}% Attrition")
plt.axhline(0.80, color="gray", linestyle="--", linewidth=1.2)
plt.title("Attrition Sensitivity (ICC = 0.10)\n(20 Schools, 15 Children/School)", fontsize=10.5, fontweight="bold")
plt.xlabel("Minimum Detectable Effect (Cohen's d)")
plt.ylabel("Statistical Power (1 - β)")
plt.ylim(0.1, 1.02)
plt.legend(fontsize=8.5)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("somaplay_rct_power_curves.png", dpi=300)
print("\nSaved sample_size_attrition_table.csv and somaplay_rct_power_curves.png")