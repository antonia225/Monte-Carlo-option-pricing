# Monte Carlo Option Pricing

Monte Carlo simulation for pricing European call and put options, validated against Black-Scholes closed-form solutions.

## Description

The script simulates the risk-neutral stock price $S_T$ under geometric Brownian motion, computes discounted payoffs, and estimates the option price with a 95% confidence interval. Results are compared against the exact Black-Scholes price across six scenarios varying volatility, time to maturity, and moneyness.

## Project Structure

```
.
├── script.py                   # Main script
├── documentatie.tex            # Mathematical and technical documentation (LaTeX source)
├── table_error_analysis.tex    # Generated error analysis table (LaTeX)
├── fig1_ST_distribution.png    # S_T simulation vs theoretical log-normal density
└── fig2_convergence_CI.png     # MC estimate convergence + 95% CI as N increases
```

## Scenarios

| Scenario | Type | S₀ | K   | r    | σ    | T   |
|----------|------|----|-----|------|------|-----|
| A        | call | 100 | 100 | 0.05 | 0.20 | 1.0 |
| B        | call | 100 | 100 | 0.05 | 0.40 | 1.0 |
| C        | call | 100 | 100 | 0.05 | 0.20 | 2.0 |
| D        | call | 100 | 120 | 0.05 | 0.20 | 1.0 |
| E        | call | 100 | 80  | 0.05 | 0.20 | 1.0 |
| F        | put  | 100 | 100 | 0.05 | 0.20 | 1.0 |

## Output

Running the script produces:

- Console table with BS price, MC estimate, 95% CI, standard error, absolute error, and whether BS falls inside the CI
- `table_error_analysis.tex` — LaTeX table ready to include in a document
- `fig1_ST_distribution.png` — histogram of simulated $S_T$ vs theoretical log-normal density
- `fig2_convergence_CI.png` — MC estimate and 95% CI band as N grows from 200 to 100,000

## Usage

**Requirements:** Python 3.9+, `numpy`, `matplotlib`.

```bash
pip install numpy matplotlib
python3 script.py
```

## Figures

![S_T distribution](fig1_ST_distribution.png)

![Convergence](fig2_convergence_CI.png)
