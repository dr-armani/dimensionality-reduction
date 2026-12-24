# Regression with many predictors: variable selection, shrinkage and dimension reduction

With many predictors, ordinary least squares (OLS) spends degrees of freedom on variables that carry no signal, and correlated predictors make its coefficients unstable. The fit looks good in sample and gets worse on new data. This repo compares three ways to handle that, in R, by out-of-sample (OOS) mean squared error (MSE):

| Approach | Methods | How it reduces dimension |
|---|---|---|
| **Select** variables | Stepwise (AIC), genetic algorithm (GA) | Keeps a subset of the predictors and drops the rest |
| **Shrink** coefficients | Lasso | An L1 penalty pulls coefficients toward zero and sets some to exactly zero |
| **Combine** variables | Principal component regression (PCR), partial least squares (PLS) | Replaces the predictors with a few linear combinations of them |

PCR and PLS differ in how they build the combinations. PCR picks directions that explain the most variance **in X**, without looking at y. PLS picks directions with the highest covariance **between X and y**.

**Short answer:** no method wins everywhere.
- When only some predictors matter and there is plenty of data, selection works best, but its gain over OLS is small.
- When predictors are many, correlated and noisy, as in the financial data, PLS and PCR cut the OLS error by about 75%.
- PLS needs far fewer components than PCR in both datasets: 12 vs. 100, and 23 vs. 136.

## 1. Stepwise, Lasso and genetic algorithm on simulated data

[`Reg.R`](Reg.R): 10,000 training and 1,000 test observations, 99 independent predictors plus an intercept. Half of the 100 true coefficients are zero. The noise variance is 1, so **an MSE of about 1 is the best any method can do**.

| Method | Test MSE | Time (seconds) |
|---|---|---|
| Full OLS | 1.007 | 0.08 |
| Stepwise (backward, AIC) | 1.005 | 169 |
| Lasso (10-fold CV) | 1.159 | 0.18 |
| Genetic algorithm | 0.995* | 677 |

- **OLS is already close to the floor.** With 100 observations per coefficient, the 50 useless variables cost little. Stepwise improves the MSE by 0.2% and takes about 2,000 times longer.
- **Lasso finds the right variables but shrinks them too much.** It keeps exactly the predictors with nonzero coefficients, but pulls each one about 0.06 toward zero. The cause is the penalty grid: `glmnet` stops its default path at λ = 0.061, which is also the value CV picks. With λ = 0.01, the test MSE falls to 1.004.
- **\*The GA result is optimistic.** The GA searches for the subset with the lowest error on the test set itself, so its MSE is not truly out of sample. OLS on the true predictors scores 1.001 on the same test set, so a score below that reflects fitting the test noise. A fair comparison would give the GA a separate validation set.

## 2. Stepwise, PCR and PLS on simulated data

[`PLS-FakeData.R`](PLS-FakeData.R): 1,000 observations, 100 predictors, 40 of them with nonzero coefficients, noise variance 1, 10-fold cross-validation. Predictors 2, 3 and 5 are built from others (correlations of about 0.6 to 0.7); the rest are independent.

![MSE by number of components, simulated data](PLS-FakeData.jpeg "Cross-validated MSE by number of components, simulated data (PCAR = PCR)")

| Method | CV MSE | Predictors or components |
|---|---|---|
| Full OLS | 1.061 | 100 |
| Stepwise (both directions, AIC) | **1.033** | 47.8 (average) |
| PCR | 1.061 | 100 |
| PLS | 1.061 | 12 |

- **Stepwise wins because the truth is sparse.** It keeps all 40 real predictors in every fold, plus about 8 useless ones.
- **PCR fails to reduce anything.** The predictors are nearly independent, so there are no dominant directions to find: the first 10 components hold only 17% of the variance in X. PCR needs all 100 components, at which point it is the same model as OLS.
- **PLS matches OLS with 12 components** because it uses y to choose its directions. It compresses the model but does not beat OLS, since those components still load on the useless predictors.

## 3. Stepwise, PCR and PLS on financial time series

[`PLS-FinancialData.R`](PLS-FinancialData.R): the outcome is Tesla's weekly log return, 2011 to November 2024. The 243 predictors are:

- **21 base series:** Tesla volume, price range and technical indicators (RSI, moving averages, momentum, volatility); S&P 500, NASDAQ and Dow returns; Ford, GM and Toyota returns; unemployment, oil price, 10-year Treasury yield and VIX
- **10 weekly lags** of each base series
- **12 time features:** trend and seasonality

Each of 10 expanding-window splits trains on the earlier weeks and tests on all later weeks, so the model is never trained on weeks that come after its test period. The training window starts at about 60% of the sample and grows with each split.

![MSE by number of components, financial data](PLS-FinancialData.jpeg "Average test MSE by number of components, financial data (PCAR = PCR)")

| Method | Average test MSE | Predictors or components | MSE vs. OLS |
|---|---|---|---|
| Full OLS | 0.0226 | 243 | |
| Stepwise (both directions, AIC) | 0.0205 | 118.2 (average) | −9% |
| PCR | 0.0057 | 136 | −75% |
| PLS | **0.0055** | 23 | **−76%** |

- **OLS overfits.** It estimates 243 coefficients from a few hundred weeks of noisy, highly correlated data (lags, moving averages and market indices that move together).
- **Stepwise barely helps.** It still keeps about 118 predictors, and with correlated candidates its choices can change from split to split.
- **PLS and PCR do much better.** PLS reaches a similar error with 23 components instead of 136, and its error rises again as more are added: the usual bias-variance trade-off.

**How to read these results**
- **This is a comparison of methods, not a trading signal.** The predictors include same-week values, such as the S&P 500 return and Tesla's own momentum, which are not known before the week ends. A forecast would use only the lags.
- **There is no "predict the average" baseline.** PLS's error is about 7.4 percentage points a week, close to Tesla's own weekly volatility, so the gain over OLS comes mostly from avoiding overfitting.
- **The number of components is chosen on the test errors** (here and in section 2), so the PCR and PLS minimums are somewhat optimistic. PCR's curve is especially jagged, so its minimum at 136 is fragile. Nested validation would fix this.

## Which method to use

| Situation | Reasonable first choice |
|---|---|
| Many more observations than predictors | OLS |
| Few predictors matter, and you need to know which | Lasso with a fine enough λ grid; stepwise if the set is small |
| Many correlated predictors, and prediction is the goal | PLS |
| Correlated predictors with a few dominant common factors | PCR |

## Run

```r
install.packages(c("glmnet", "GA", "MASS", "caret", "pls", "ggplot2"))
source("Reg.R")            # about 15 minutes, mostly the GA and stepwise
source("PLS-FakeData.R")
```

The simulations use a fixed seed. Run `PLS-FinancialData.R` section by section in RStudio, with your own free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html) in `fredr_set_key()`. It downloads prices up to the current date, so its numbers will differ from those above.

**Methods:** stepwise regression, Lasso, genetic algorithm, PCR, PLS, k-fold cross-validation, expanding-window validation.
