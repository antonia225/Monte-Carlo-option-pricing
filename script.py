import numpy as np
import math
import matplotlib.pyplot as plt

# MARK: - Normal CDF

def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

# MARK: - Black–Scholes (fara dividende)

def bs_call_price(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    if T <= 0 or sigma <= 0:
        return max(S0 - K, 0.0)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)

def bs_put_price(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    if T <= 0 or sigma <= 0:
        return max(K - S0, 0.0)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S0 * norm_cdf(-d1)

# MARK: - Monte Carlo

def mc_option_price(
    S0: float, K: float, r: float, sigma: float, T: float,
    N: int, option_type: str = "call", seed: int = 42
):
    rng = np.random.default_rng(seed)

    # Simulare S_T in masura neutra la risc
    Z = rng.standard_normal(N)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    # Payoff
    if option_type == "call":
        payoff = np.maximum(ST - K, 0.0)
    elif option_type == "put":
        payoff = np.maximum(K - ST, 0.0)
    else:
        raise ValueError("option_type trebuie sa fie 'call' sau 'put'")

    # Payoff actualizat (variabilele X_i)
    disc = math.exp(-r * T)
    X = disc * payoff

    # Estimare + eroare standard + IC 95%
    price_hat = float(X.mean())
    s = float(X.std(ddof=1))
    se = s / math.sqrt(N)
    z = 1.96 
    ci_low = price_hat - z * se
    ci_high = price_hat + z * se

    return {
        "ST": ST,
        "price_hat": price_hat,
        "s": s,
        "se": se,
        "ci95": (ci_low, ci_high),
    }

# MARK: - Figura 1

def plot_ST_distribution(ST, S0, r, sigma, T, filename="fig1_ST_distribution.png"):
    # ln(S_T) ~ Normal(m, v)
    m = math.log(S0) + (r - 0.5 * sigma**2) * T
    v = sigma**2 * T

    plt.figure()
    plt.hist(ST, bins=60, density=True)

    # densitate lognormala
    x = np.linspace(max(1e-6, float(np.min(ST))), float(np.max(ST)), 600)
    dens = (1.0 / (x * math.sqrt(2.0 * math.pi * v))) * np.exp(-(np.log(x) - m) ** 2 / (2.0 * v))
    plt.plot(x, dens)

    plt.title("Distributia lui S_T: simulare vs densitate log-normala teoretica")
    plt.xlabel("S_T")
    plt.ylabel("Densitate")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()

# MARK: - Figura 2

def plot_convergence(S0, K, r, sigma, T, option_type="call", filename="fig2_convergence_CI.png"):
    N_list = [200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    estimates, lo_list, hi_list = [], [], []

    for i, N in enumerate(N_list):
        out = mc_option_price(S0, K, r, sigma, T, N, option_type=option_type, seed=100 + i)
        estimates.append(out["price_hat"])
        lo_list.append(out["ci95"][0])
        hi_list.append(out["ci95"][1])

    bs = bs_call_price(S0, K, r, sigma, T) if option_type == "call" else bs_put_price(S0, K, r, sigma, T)

    plt.figure()
    plt.xscale("log")
    plt.plot(N_list, estimates, marker="o", linestyle="-")
    plt.fill_between(N_list, lo_list, hi_list, alpha=0.25)
    plt.hlines(bs, xmin=min(N_list), xmax=max(N_list), linestyles="dashed")

    plt.title(f"Convergenta MC + IC 95% ({option_type})")
    plt.xlabel("Numar simulari N (log)")
    plt.ylabel("Pret")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()

# MARK: - Rulare scenarii 

def main():
    # Scenarii (A–F)
    scenarios = [
        ("A", "call", 100, 100, 0.05, 0.20, 1.0),
        ("B", "call", 100, 100, 0.05, 0.40, 1.0),
        ("C", "call", 100, 100, 0.05, 0.20, 2.0),
        ("D", "call", 100, 120, 0.05, 0.20, 1.0),
        ("E", "call", 100,  80, 0.05, 0.20, 1.0),
        ("F", "put",  100, 100, 0.05, 0.20, 1.0),
    ]

    N = 200_000

    print(
        "Scenariu | Tip | S0 | K | r | sigma | T | "
        "BS | MC | CI95_low | CI95_high | SE | AbsError | HalfWidth95 | ErrRatio | BS_in_CI95"
    )

    rows = []
    inside_flags = []

    for name, opt, S0, K, r, sigma, T in scenarios:
        bs = bs_call_price(S0, K, r, sigma, T) if opt == "call" else bs_put_price(S0, K, r, sigma, T)

        out = mc_option_price(S0, K, r, sigma, T, N, option_type=opt, seed=123)
        mc = out["price_hat"]
        lo, hi = out["ci95"]
        se = out["se"]

        # Analiza erorii vs estimare teoretica (CLT)
        abs_error = abs(mc - bs)
        half_width_95 = 1.96 * se
        err_ratio = abs_error / half_width_95 if half_width_95 > 0 else float("nan")
        bs_in_ci = (bs >= lo) and (bs <= hi)

        inside_flags.append(bs_in_ci)

        rows.append({
            "Scenario": name,
            "Type": opt,
            "S0": S0,
            "K": K,
            "r": r,
            "sigma": sigma,
            "T": T,
            "BS": bs,
            "MC": mc,
            "CI95_low": lo,
            "CI95_high": hi,
            "SE": se,
            "AbsError": abs_error,
            "HalfWidth95": half_width_95,
            "ErrRatio": err_ratio,
            "BS_in_CI95": bs_in_ci
        })

        print(
            f"{name:7s} | {opt:4s} | {S0:3.0f} | {K:3.0f} | {r:.2f} | {sigma:.2f}  | {T:.1f} | "
            f"{bs:8.4f} | {mc:8.4f} | {lo:9.4f} | {hi:10.4f} | {se:.6f} | "
            f"{abs_error:8.4f} | {half_width_95:11.4f} | {err_ratio:8.3f} | {str(bs_in_ci):10s}"
        )

    coverage = sum(inside_flags) / len(inside_flags)
    print(f"\nCoverage pe scenarii (proportia BS in IC95): {coverage:.3f}")

    # Export LaTeX
    latex_file = "table_error_analysis.tex"
    with open(latex_file, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[h!]\\centering\n")
        f.write("\\caption{Analiza erorii: comparație între eroarea observată și semilățimea IC la 95\\%.}\n")
        f.write("\\begin{tabular}{cccccc}\\hline\n")
        f.write("Scen. & $V_{BS}$ & $\\hat V_{MC}$ & $|\\hat V_{MC}-V_{BS}|$ & $1.96\\,SE$ & $\\rho$ \\\\\\hline\n")
        for row in rows:
            f.write(
                f"{row['Scenario']} & {row['BS']:.4f} & {row['MC']:.4f} & {row['AbsError']:.4f} & "
                f"{row['HalfWidth95']:.4f} & {row['ErrRatio']:.3f} \\\\\n"
            )
        f.write("\\hline\\end{tabular}\n\\end{table}\n")
    print(f"Salvat: {latex_file}")

    # Figuri pentru scenariul A
    S0, K, r, sigma, T = 100, 100, 0.05, 0.20, 1.0
    outA = mc_option_price(S0, K, r, sigma, T, N, option_type="call", seed=999)
    plot_ST_distribution(outA["ST"], S0, r, sigma, T, filename="fig1_ST_distribution.png")
    plot_convergence(S0, K, r, sigma, T, option_type="call", filename="fig2_convergence_CI.png")

    print("\nFisiere generate:")
    print("- fig1_ST_distribution.png")
    print("- fig2_convergence_CI.png")
    print("- table_error_analysis.tex")

if __name__ == "__main__":
    main()
    