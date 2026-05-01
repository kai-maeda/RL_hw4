"""
RL HW4 — Bayesian Multi-Armed Bandits (Housing Track)

Five NYC boroughs as arms. Each arm k has unknown parameter θ_k = P(quarterly
return exceeds 3% threshold). Beta–Bernoulli conjugate updates.

Algorithms compared:
  1. UCB1            (frequentist baseline)
  2. Bayes-UCB       (posterior quantile)
  3. Thompson Sampling
  4. Greedy          (posterior mean, no exploration bonus)

Outputs:
  fig1_regret.png       — cumulative regret with 95% CI
  fig2_posteriors.png   — posterior densities at t=50,100,200
  fig3_info_ratio.png   — information ratio Γ_t for TS
  results_table.csv     — final regret + 95% CI per algorithm
  analysis.md           — 300-word analysis (separate file)
"""

import numpy as np
from scipy.stats import beta as beta_dist
import matplotlib.pyplot as plt
import pandas as pd

# ─────────────────────────────────────────────────────────────
# 1. BETA POSTERIOR CLASS
# ─────────────────────────────────────────────────────────────
class BetaPosterior:
    """Beta(α, β) posterior with Bernoulli conjugate updates."""

    def __init__(self, alpha, beta):
        self.alpha = float(alpha)
        self.beta  = float(beta)

    def update(self, y):
        """Bernoulli update: y ∈ {0, 1}."""
        self.alpha += y
        self.beta  += (1 - y)

    def sample(self, rng=None):
        """Draw one sample θ̂ ~ Beta(α, β)."""
        rng = rng or np.random
        return rng.beta(self.alpha, self.beta)

    def mean(self):
        return self.alpha / (self.alpha + self.beta)

    def quantile(self, q):
        """Inverse CDF (q-th quantile) of Beta(α, β)."""
        return beta_dist.ppf(q, self.alpha, self.beta)


# ─────────────────────────────────────────────────────────────
# 2. HOUSING TRACK — BOROUGH ARMS SETUP
# ─────────────────────────────────────────────────────────────
BOROUGHS = ['Manhattan', 'Brooklyn', 'Queens', 'Bronx', 'Staten Island']
K = len(BOROUGHS)
T = 200   # 200 quarterly investment decisions = 5 years × 4 quarters × 5 boroughs / 5 simultaneous arms

# Historical average cap rates from 2010–2017 (rough NYC-market estimates).
# Bronx and Queens historically ran higher cap rates than Manhattan.
HIST_CAP_RATE = {
    'Manhattan':     0.035,
    'Brooklyn':      0.045,
    'Queens':        0.055,
    'Bronx':         0.065,
    'Staten Island': 0.055,
}

# True success probabilities θ_k = P(quarterly return > 3%).
# Higher cap rates ≈ higher chance of beating the 3% bar but with more volatility,
# and Manhattan's lower cap rate is offset by stronger appreciation history.
TRUE_THETA = np.array([0.45, 0.55, 0.60, 0.50, 0.40])
THETA_STAR = TRUE_THETA.max()                 # Queens
A_STAR     = int(np.argmax(TRUE_THETA))

# Prior per assignment spec: α_k = 2, β_k = max(5, 1/ĉr_k).
ALPHA_PRIOR = np.array([2.0] * K)
BETA_PRIOR  = np.array([max(5.0, 1.0 / HIST_CAP_RATE[b]) for b in BOROUGHS])

print("Housing Track setup:")
for i, b in enumerate(BOROUGHS):
    print(f"  {b:<14}  prior=Beta({ALPHA_PRIOR[i]:.0f}, {BETA_PRIOR[i]:.1f}), "
          f"prior mean={ALPHA_PRIOR[i]/(ALPHA_PRIOR[i]+BETA_PRIOR[i]):.3f}, "
          f"true θ={TRUE_THETA[i]:.2f}")
print(f"  Optimal arm: {BOROUGHS[A_STAR]} with θ*={THETA_STAR:.2f}\n")


# ─────────────────────────────────────────────────────────────
# 3. BANDIT ALGORITHMS
# ─────────────────────────────────────────────────────────────
def run_ucb1(rng):
    """UCB1: frequentist baseline. argmax_k μ̂_k + sqrt(2 ln t / n_k)."""
    counts = np.zeros(K)
    sums   = np.zeros(K)
    actions, rewards = np.zeros(T, dtype=int), np.zeros(T)
    for t in range(T):
        if t < K:
            a = t                                   # play each arm once
        else:
            mu_hat = sums / counts
            bonus  = np.sqrt(2 * np.log(t + 1) / counts)
            a = int(np.argmax(mu_hat + bonus))
        y = rng.binomial(1, TRUE_THETA[a])
        counts[a] += 1
        sums[a]   += y
        actions[t], rewards[t] = a, y
    return actions, rewards


def run_bayes_ucb(rng):
    """Bayes-UCB: argmax_k Q(1 - 1/t, posterior_k)."""
    posts = [BetaPosterior(ALPHA_PRIOR[k], BETA_PRIOR[k]) for k in range(K)]
    actions, rewards = np.zeros(T, dtype=int), np.zeros(T)
    for t in range(T):
        q = 1.0 - 1.0 / (t + 1)                     # avoid q=1 at t=0
        ucb = np.array([p.quantile(q) for p in posts])
        a = int(np.argmax(ucb))
        y = rng.binomial(1, TRUE_THETA[a])
        posts[a].update(y)
        actions[t], rewards[t] = a, y
    return actions, rewards, posts


def run_thompson(rng):
    """Thompson Sampling: sample θ̂_k ~ posterior, play argmax."""
    posts = [BetaPosterior(ALPHA_PRIOR[k], BETA_PRIOR[k]) for k in range(K)]
    actions, rewards = np.zeros(T, dtype=int), np.zeros(T)
    samples_history = np.zeros((T, K))
    for t in range(T):
        samples = np.array([p.sample(rng) for p in posts])
        samples_history[t] = samples
        a = int(np.argmax(samples))
        y = rng.binomial(1, TRUE_THETA[a])
        posts[a].update(y)
        actions[t], rewards[t] = a, y
    return actions, rewards, posts, samples_history


def run_greedy(rng):
    """Greedy: argmax posterior mean, no exploration bonus."""
    posts = [BetaPosterior(ALPHA_PRIOR[k], BETA_PRIOR[k]) for k in range(K)]
    actions, rewards = np.zeros(T, dtype=int), np.zeros(T)
    for t in range(T):
        means = np.array([p.mean() for p in posts])
        a = int(np.argmax(means))
        y = rng.binomial(1, TRUE_THETA[a])
        posts[a].update(y)
        actions[t], rewards[t] = a, y
    return actions, rewards


# ─────────────────────────────────────────────────────────────
# 4. RUN REPLICATIONS
# ─────────────────────────────────────────────────────────────
N_REPS = 100

regret_ucb1   = np.zeros((N_REPS, T))
regret_bucb   = np.zeros((N_REPS, T))
regret_ts     = np.zeros((N_REPS, T))
regret_greedy = np.zeros((N_REPS, T))

# Storage for figure 2 (posterior snapshots) and figure 3 (info ratio)
ts_posteriors_snap = {50: [], 100: [], 200: []}    # one entry per replication
ts_samples_all     = np.zeros((N_REPS, T, K))      # for info ratio computation
ts_actions_all     = np.zeros((N_REPS, T), dtype=int)

print(f"Running {N_REPS} replications × T={T} steps × 4 algorithms …")
for rep in range(N_REPS):
    rng = np.random.default_rng(rep)

    # UCB1
    a_ucb,  _ = run_ucb1(np.random.default_rng(rep + 10_000))
    regret_ucb1[rep]   = np.cumsum(THETA_STAR - TRUE_THETA[a_ucb])

    # Bayes-UCB
    a_buc,  _, _ = run_bayes_ucb(np.random.default_rng(rep + 20_000))
    regret_bucb[rep]   = np.cumsum(THETA_STAR - TRUE_THETA[a_buc])

    # Thompson Sampling — also collect samples & posterior snapshots
    a_ts, _, posts_ts, samples_ts = run_thompson(np.random.default_rng(rep + 30_000))
    regret_ts[rep]     = np.cumsum(THETA_STAR - TRUE_THETA[a_ts])
    ts_samples_all[rep] = samples_ts
    ts_actions_all[rep] = a_ts

    # Snapshot posteriors at t=50, 100, 200 (we re-run TS for clean snapshot extraction)
    # Easier: just record (α, β) tuples by re-running the trajectory snapshots
    posts_snap = [BetaPosterior(ALPHA_PRIOR[k], BETA_PRIOR[k]) for k in range(K)]
    rng_snap   = np.random.default_rng(rep + 30_000)
    snapshot_t = {50: None, 100: None, 200: None}
    for t in range(T):
        samples = np.array([p.sample(rng_snap) for p in posts_snap])
        a = int(np.argmax(samples))
        y = rng_snap.binomial(1, TRUE_THETA[a])
        posts_snap[a].update(y)
        if (t + 1) in snapshot_t:
            snapshot_t[t + 1] = [(p.alpha, p.beta) for p in posts_snap]
    for t_key in (50, 100, 200):
        ts_posteriors_snap[t_key].append(snapshot_t[t_key])

    # Greedy
    a_g,  _ = run_greedy(np.random.default_rng(rep + 40_000))
    regret_greedy[rep] = np.cumsum(THETA_STAR - TRUE_THETA[a_g])

print("Replications complete.\n")


# ─────────────────────────────────────────────────────────────
# 5. FIGURE 1 — CUMULATIVE REGRET WITH 95% CI
# ─────────────────────────────────────────────────────────────
def plot_with_ci(ax, regret_matrix, label, color):
    mean = regret_matrix.mean(axis=0)
    se   = regret_matrix.std(axis=0, ddof=1) / np.sqrt(N_REPS)
    ci   = 1.96 * se
    t = np.arange(1, T + 1)
    ax.plot(t, mean, label=label, color=color, lw=2)
    ax.fill_between(t, mean - ci, mean + ci, color=color, alpha=0.18)

fig, ax = plt.subplots(figsize=(9, 5))
plot_with_ci(ax, regret_ucb1,   'UCB1',              'steelblue')
plot_with_ci(ax, regret_bucb,   'Bayes-UCB',         'darkorange')
plot_with_ci(ax, regret_ts,     'Thompson Sampling', 'green')
plot_with_ci(ax, regret_greedy, 'Greedy',            'crimson')
ax.set_xlabel('Quarterly decision $t$')
ax.set_ylabel('Cumulative regret')
ax.set_title('Cumulative Regret — Housing Track (5 boroughs, 100 reps)')
ax.legend(loc='upper left')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig1_regret.png', dpi=150)
plt.close()
print("Saved fig1_regret.png")


# ─────────────────────────────────────────────────────────────
# 6. FIGURE 2 — POSTERIOR DISTRIBUTIONS AT t=50, 100, 200 (TS)
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
x_grid    = np.linspace(0.0, 1.0, 400)
colors    = plt.cm.viridis(np.linspace(0.1, 0.9, K))

for col, t_key in enumerate([50, 100, 200]):
    ax = axes[col]
    # Average posteriors across replications: take mean (α, β) at this t
    avg_alpha = np.zeros(K)
    avg_beta  = np.zeros(K)
    for rep in range(N_REPS):
        for k in range(K):
            a, b = ts_posteriors_snap[t_key][rep][k]
            avg_alpha[k] += a
            avg_beta[k]  += b
    avg_alpha /= N_REPS
    avg_beta  /= N_REPS

    for k in range(K):
        pdf = beta_dist.pdf(x_grid, avg_alpha[k], avg_beta[k])
        ax.plot(x_grid, pdf, color=colors[k], lw=2,
                label=f"{BOROUGHS[k]} (θ={TRUE_THETA[k]:.2f})")
        ax.axvline(TRUE_THETA[k], color=colors[k], ls=':', alpha=0.5)
    ax.set_title(f"$t = {t_key}$")
    ax.set_xlabel(r"$\theta$")
    if col == 0:
        ax.set_ylabel("Posterior density")
    ax.grid(alpha=0.3)

axes[-1].legend(loc='upper right', fontsize=8)
fig.suptitle('Posterior Distributions over Time (Thompson Sampling, averaged across reps)',
             fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('fig2_posteriors.png', dpi=150)
plt.close()
print("Saved fig2_posteriors.png")


# ─────────────────────────────────────────────────────────────
# 7. FIGURE 3 — INFORMATION RATIO Γ_t FOR THOMPSON SAMPLING
# ─────────────────────────────────────────────────────────────
# Practical estimator (Russo & Van Roy 2016 spirit):
#   Γ_t = (Δ_t)^2 / g_t
#   Δ_t = E[θ* - θ_{a_t}]                  (expected single-step regret)
#   g_t = Var across reps of P(a_t = a*)   (information about optimal arm)
# We estimate Δ_t as the mean across reps of single-step regret,
# and g_t as the variance across reps of the indicator {a_t = a*},
# clamped to a small positive floor for numerical stability.

single_step_regret = THETA_STAR - TRUE_THETA[ts_actions_all]   # (N_REPS, T)
delta_t            = single_step_regret.mean(axis=0)           # (T,)

picked_optimal    = (ts_actions_all == A_STAR).astype(float)   # (N_REPS, T)
g_t               = picked_optimal.var(axis=0, ddof=1) + 1e-4  # variance of optimal-arm picks
gamma_t           = (delta_t ** 2) / g_t                        # (T,)

# Light smoothing (rolling 10-step mean) since both numerator and denominator
# are noisy at small t.
def rolling_mean(x, w=10):
    out = np.copy(x)
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = x[lo:i + 1].mean()
    return out

gamma_smoothed = rolling_mean(gamma_t, w=10)

fig, ax = plt.subplots(figsize=(9, 4.5))
t_axis = np.arange(1, T + 1)
ax.plot(t_axis, gamma_t,        color='lightblue', lw=1, alpha=0.7, label='raw $\\Gamma_t$')
ax.plot(t_axis, gamma_smoothed, color='steelblue', lw=2, label='smoothed (10-step)')
ax.set_xlabel('Quarterly decision $t$')
ax.set_ylabel(r'Information ratio $\Gamma_t$')
ax.set_title('Information Ratio — Thompson Sampling on Housing Track')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig3_info_ratio.png', dpi=150)
plt.close()
print("Saved fig3_info_ratio.png")


# ─────────────────────────────────────────────────────────────
# 8. RESULTS TABLE
# ─────────────────────────────────────────────────────────────
def summarise(reg_matrix, name):
    final = reg_matrix[:, -1]
    mean  = final.mean()
    se    = final.std(ddof=1) / np.sqrt(N_REPS)
    ci_lo = mean - 1.96 * se
    ci_hi = mean + 1.96 * se
    return dict(algorithm=name, final_regret=mean, se=se,
                ci_low=ci_lo, ci_high=ci_hi)

rows = [
    summarise(regret_ucb1,   'UCB1'),
    summarise(regret_bucb,   'Bayes-UCB'),
    summarise(regret_ts,     'Thompson Sampling'),
    summarise(regret_greedy, 'Greedy'),
]
results = pd.DataFrame(rows)
results.to_csv('results_table.csv', index=False)

print("\n" + "═" * 70)
print(f"FINAL CUMULATIVE REGRET AT T={T} (mean ± 95% CI, n={N_REPS})")
print("═" * 70)
print(f"{'Algorithm':<22} {'Mean':>10} {'SE':>8} {'95% CI':>22}")
print("─" * 70)
for r in rows:
    print(f"{r['algorithm']:<22} {r['final_regret']:>10.2f} {r['se']:>8.2f} "
          f"  [{r['ci_low']:>7.2f}, {r['ci_high']:>7.2f}]")
print("═" * 70)
print("\nSaved results_table.csv")
print("All figures saved.")
