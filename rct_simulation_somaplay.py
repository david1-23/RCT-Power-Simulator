import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Parameters for SomaPlay Cluster-Randomized Controlled Trial (cRCT)
# 4-6 year old children in Nairobi ECDE centers/schools
alpha = 0.05
power_target = 0.80
z_alpha = stats.norm.ppf(1 - alpha / 2)
z_beta = stats.norm.ppf(power_target)

# 1. Design Effect & Sample Size under different ICC and cluster sizes (m = children per school/classroom)
iccs = [0.02, 0.05, 0.10, 0.15]
m_values = [10, 15, 20]
target_mdes = [0.35, 0.40, 0.50] # Standardized effect size (Cohen's d)

def design_effect(m, icc):
    return 1 + (m - 1) * icc

def required_clusters_per_arm(mde, m, icc, alpha=0.05, power=0.80, p=0.5):
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    deff = design_effect(m, icc)
    # Individual RCT total N for equal arms (p=0.5): N_ind = 4 * (za + zb)^2 / mde^2
    n_per_arm_ind = 2 * ((za + zb) ** 2) / (mde ** 2)
    n_per_arm_cluster = n_per_arm_ind * deff
    clusters_per_arm = np.ceil(n_per_arm_cluster / m)
    return int(clusters_per_arm), int(clusters_per_arm * m), round(deff, 2)

# Build attrition sensitivity table for MDE = 0.40 SD (common realistic EdTech/language intervention effect)
rows = []
for m in [10, 15]:
    for icc in [0.05, 0.10, 0.15]:
        k_arm, n_arm, deff = required_clusters_per_arm(0.40, m, icc)
        n_total_base = n_arm * 2
        k_total_base = k_arm * 2
        n_att_10 = int(np.ceil(n_total_base / (1 - 0.10)))
        n_att_15 = int(np.ceil(n_total_base / (1 - 0.15)))
        n_att_20 = int(np.ceil(n_total_base / (1 - 0.20)))
        rows.append({
            "Cluster Size (m)": m,
            "ICC": icc,
            "Design Effect": deff,
            "Schools/Arm": k_arm,
            "Total Schools": k_total_base,
            "Baseline N (0% att)": n_total_base,
            "Inflated N (10% att)": n_att_10,
            "Inflated N (15% att)": n_att_15,
            "Inflated N (20% att)": n_att_20,
        })

df_sens = pd.DataFrame(rows)
print("=== Sample Size & Attrition Sensitivity Table (Target MDE = 0.40 SD, 80% Power, alpha = 0.05) ===")
print(df_sens.to_string(index=False))

# 2. MDE given a fixed number of total schools (e.g., 20 schools, 10 per arm, m = 15 children/school => N = 300)
print("\n=== MDE for Fixed Pilot/Scale Scenarios (alpha = 0.05, 80% Power) ===")
def calc_mde(total_clusters, m, icc, attrition=0.0, alpha=0.05, power=0.80):
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    m_eff = m * (1 - attrition)
    deff = 1 + (m_eff - 1) * icc
    k_arm = total_clusters / 2
    n_arm_eff = k_arm * m_eff
    mde = (za + zb) * np.sqrt((2 * deff) / n_arm_eff)
    return round(mde, 3)

mde_rows = []
for total_k, m in [(10, 15), (20, 15), (30, 15)]:
    for icc in [0.05, 0.10, 0.15]:
        mde_rows.append({
            "Total Schools": total_k,
            "m (per school)": m,
            "Total N": total_k * m,
            "ICC": icc,
            "MDE (0% att)": calc_mde(total_k, m, icc, 0.0),
            "MDE (10% att)": calc_mde(total_k, m, icc, 0.10),
            "MDE (15% att)": calc_mde(total_k, m, icc, 0.15),
            "MDE (20% att)": calc_mde(total_k, m, icc, 0.20),
        })
df_mde = pd.DataFrame(mde_rows)
print(df_mde.to_string(index=False))

# 3. Generate clean Power Curves Plot
mde_grid = np.linspace(0.15, 0.75, 200)
total_k = 20
m = 15
k_arm = total_k / 2

def calc_power(mde, k_arm, m, icc, attrition=0.0, alpha=0.05):
    za = stats.norm.ppf(1 - alpha / 2)
    m_eff = m * (1 - attrition)
    deff = 1 + (m_eff - 1) * icc
    n_arm_eff = k_arm * m_eff
    se = np.sqrt((2 * deff) / n_arm_eff)
    return stats.norm.cdf(mde / se - za)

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
plt.savefig("somaplay_rct_power_curves.png", dpi=200)
print("\nSaved somaplay_rct_power_curves.png")