# Scope and limitations

This repository supports an inspectable internal modeling result. It does not establish a universal yield-strength predictor.

- **Proxy grouping is not source independence.** Descriptor–processing equality controls one important overlap route. It cannot certify alloy identity, database independence, or independence of repeated measurements. Near-duplicates and shared compositions with different processing may remain.
- **The historical holdout was already examined.** Reproducing it verifies the calculation, not an untouched test procedure. New development comparisons do not restore that independence.
- **Incomplete processing and microstructure.** Broad categories omit detailed temper, time–temperature histories, product form, grain structure, dislocations, precipitates and test conditions. Within-group target scatter may reflect missing variables, source differences and/or measurement variation, not solely measurement noise.
- **No established external validation.** Neither random internal splits nor the prior small MatWeb pilot validates the compact descriptor model on independent sources. That pilot used a different input/model route and is not included as evidence here.
- **No extrapolation guarantee.** Performance within the sampled domain does not justify predicting Zr-rich compositions outside the training range. No dedicated Al–Mg–Zr–Si model is certified by this release.
- **SHAP is an attribution, not a mechanism.** Correlated features can share or exchange importance. A predictive association does not isolate a physical strengthening contribution or establish causality.
- **No demonstrated descriptor accuracy gain.** The controlled composition-versus-descriptor comparison has very similar mean errors. This does not establish statistical equivalence, and it does not support claiming that the physical descriptors improve accuracy over composition.
- **No calibrated prediction intervals.** Previously explored intervals relied on assumptions that are not established for these dependent rows and development-used calibration data. This release does not label them calibrated or promise 90% coverage.
- **Numerical reproducibility has a defined boundary.** The scripts verify aligned tables, partitions, predictions and metrics. They do not certify original experiments or independently rebuild the supplied DFT/CALPHAD-derived descriptor values.

## Release versus earlier manuscript values

The release uses genuinely different group-disjoint resamples. Earlier exploratory tables used other splits, and one earlier repeated-fold procedure did not create distinct partitions. Those tables and correction archives are deliberately not presented as current results. Likewise, CatBoost's implemented one-hot encoding differs from a native-categorical description in an earlier draft.

The processing-block importance is reported using the absolute **net** signed contribution. The older sum of mean absolute indicator values (approximately 74.2 MPa) must not be substituted for this release's net block magnitude (approximately 47.1 MPa).

These distinctions are retained so future manuscripts can cite the exact experiment they describe. This repository does not automatically update or supersede the coauthors' manuscript.
