# Five-year surface pollution hindcasts

Can a model predict a city's annual average particle concentration five years ahead from ten years of monthly history?

For each pollutant, issue all 60 monthly predictions at the same cutoff. Keep the subsequent measurements out of fitting, preprocessing and inference. Average the 12 months of each forecast year within each city before comparing cities. Report MAE and RMSE in the source unit. Year five is primary, with years one and three as checks.

Only reusable methods and tests belong in this public repository. Keep measurements, internal references, locations, fitted runs and scores under the ignored private directory or on controlled storage.
