# Which comparisons earn a place?

The test rewards a good estimate of the city's annual level five years ahead. A model can capture winter peaks and still miss that level. Include both simple references and trained alternatives so that gains over repeating recent conditions are visible.

## What each row tests

| Method | How it makes the forecast | Why keep it |
|---|---|---|
| LastYear | Copy the last January into every future January and repeat for the other months. | Tests whether the very latest year is enough. |
| Climatology | Average all ten past Januaries, all ten Februaries and so on. | Measures the value of a stable long-run seasonal pattern. |
| Recent3 | Use the last three occurrences of each month. | A middle ground between an unusual last year and outdated history. Three years is a design choice. |
| DampedHW | Fit a local level, seasonal pattern and slope for each city. Gradually reduce the future effect of the slope. | A trained statistical method that avoids extrapolating a temporary trend indefinitely. |
| LightGBM | Start from Recent3. A sequence of decision trees learns corrections from other historical examples with similar levels, fluctuations and lead times. | A strong nonlinear option for small tables, fast on a CPU. |
| DLinear | Smooth each input with a 13-month moving average. Two linear maps forecast the smooth part and the remaining fluctuations separately, then add them. | Shows how far simple learned weights can go before adding complex machinery. |
| NHiTS | Start with a broad outline of the next five years. Add corrections at finer scales, each working on what earlier blocks left unexplained. | Tests whether explicitly separating slow and fast changes helps annual levels. |
| PatchTST | Read seven overlapping one-year segments spaced six months apart. Attention learns which segments help interpret each other, then predicts all months together. | A modern Transformer comparison with a natural yearly grouping and modest compute. |

The last three are compact, task-specific implementations. Their scores describe these variants. They are not reproductions of published results on unrelated data.

## Research basis and limits

- The [forecasting toolbox](https://otexts.com/fpp3/toolbox.html) describes the mean and seasonal naïve benchmarks. The short and full same-month averages here adapt those ideas. There is no universal three-year rule.
- [Gardner and McKenzie, 1985](https://www.bauer.uh.edu/egardner/3301H%20Operations%20Management/ESG%20Publications/1985%20Forecasting%20trends.pdf) motivate shrinking a trend over time. [Hyndman and Athanasopoulos, chapter 8](https://otexts.com/fpp3/exponential-smoothing.html) cover seasonal smoothing. We fit additive damped Holt–Winters with period 12, estimated initialization and per-series mean scaling. We project the last 12 updated seasonal states explicitly. The saved state includes scale, terminal level, slope, damping, 12 seasonal effects and three smoothing coefficients.
- [Ke et al., NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) introduce LightGBM. [Montero-Manso and Hyndman, 2021](https://doi.org/10.1016/j.ijforecast.2021.03.004) discuss learning one forecast rule from many series. Here one model per pollutant uses 120 trees, up to 31 leaves each, learning rate 0.06, minimum 100 records per leaf and 90% feature sampling. Absolute-error loss targets the difference from Recent3. Inputs include historical same-season values, annual levels, spread, recent values and forecast lead. The lead's sine and cosine encode calendar position relative to the cutoff.
- [Zeng et al., AAAI 2023](https://arxiv.org/pdf/2205.13504) give the DLinear decomposition. We use one shared pair of 48-to-60 maps, with replicated edges in the moving average. The filter only sees the input window.
- [Challu et al., AAAI 2023](https://arxiv.org/pdf/2201.12886) combine coarse sampling and interpolation in N-HiTS. Our three blocks use maxima over 12, 3 and 1 months, two 64-unit layers each and 5, 20 and 60 output knots. The first two blocks also reconstruct part of the input for residual learning. We use linear interpolation.
- [Nie et al., ICLR 2023](https://arxiv.org/pdf/2211.14730) describe PatchTST. Our single-series version uses width 32, two encoder layers, four attention heads, a 64-unit feed-forward layer, dropout 0.1 and one flattened output head. No cross-city attention is used.

A useful future extension is a separately identified frozen model. The [Chronos paper](https://arxiv.org/abs/2403.07815) describes the original token-based model. The [Chronos-Bolt card](https://huggingface.co/amazon/chronos-bolt-tiny) describes a different direct forecasting implementation. For an exploratory row, pin a revision, check training-set overlap and licensing, run locally on 120 values, request 60 steps and take the median. Until overlap is resolved, keep this separate from methods trained only on the specified history. It is excluded from the implemented eight.

## Fair use of a short history

The forecast origin is December 2020. Each predictor can use the same 120 historical values. No observed values after the origin enter fitting or prediction. Keeping a single substance per run prevents hidden gains from extra inputs. Fix the city definition before scoring.

There are zero complete examples with a 120-month input and a further 60-month output in a 120-month record. For supervised models, slide a 48-month input and 60-month label window by one month through the record. This gives 13 overlapping pairs per city. The first input is 2011–2014 and the first output 2015–2019. The last pair is 2012–2015 and 2016–2020. At inference, use 2017–2020 to predict 2021–2025. All cities contribute training examples. The task is forecasting known cities. The windows share most of their months, and are not independent five-year experiments.

Each neural input is standardized by its own mean and standard deviation. Training labels use those same input statistics. Restore the original scale after forecasting. The loss adds mean absolute monthly error to mean absolute error on five annual means, both on the standardized scale. Optimize with AdamW for 16 epochs, batch size 256, gradient clipping at 1, learning rate 0.003 for DLinear and N-HiTS or 0.001 for PatchTST. Hyperparameters are fixed for all substances. There is no search using the 2021–2025 scores.

Three seeds (11, 29, 47) apply to the four pooled models. Compute a score for each run before taking the mean and sample standard deviation across seeds. The other four rows are deterministic. Repeating identical inference does not provide independent evidence. Report neural parameter counts and fractions separately from local coefficients and tree counts. DLinear, N-HiTS and PatchTST have 5,880, 28,789 and 31,228 trainable parameters, respectively, all trainable. There is no meaningful shared neural weight percentage for the other methods.

## What the errors mean

Clip all negative monthly forecasts at zero. For each city and year take the arithmetic mean of its 12 monthly forecasts and subtract the mean of the 12 reference months. Each month receives equal weight. MAE averages the absolute values of these differences across cities. RMSE squares the differences before averaging, then takes a square root. It responds more to large misses. Signed bias is positive for overprediction. All three retain the pollutant's unit.

For example, city errors of +2 and −4 give an MAE of 3, an RMSE of about 3.16 and bias of −1. Opposite errors within one year can cancel before scoring. This table cannot establish accuracy on daily peaks.

Geographic checks use city ID suffixes as country groups. One check gives each group equal weight. A second draws groups with replacement 5,000 times, retains their cities together, and compares city-weighted MAE with Recent3 on identical draws. Report the 2.5th and 97.5th percentiles of that difference as a descriptive sensitivity range. It does not capture uncertainty across time periods, cross-border dependence or the choice of city boundaries.

## What to test next

Before refining settings, reserve an earlier origin. If earlier maps are permitted, use 2006–2015 as history and 2016–2020 as the five-year validation outcome. This keeps the training window length the same. Lock all choices before testing a new, untouched origin. Report previously inspected test results as exploratory when revising a method. Adding emissions, future weather or other channels changes the information available to a model and merits a separate comparison.
