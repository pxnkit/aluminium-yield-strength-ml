# Contributing

Please open an issue with the scientific question, input provenance and exact command before proposing a methodological change. Include library versions and a minimal reproduction for bugs.

Keep the historical split manifest and reference outputs unchanged. Write new experiments to a separate output directory and report the prediction target, grouping rule, preprocessing fit boundary, selection procedure and evaluation weighting. Any model selection must stay within development data; examining the historical holdout does not make it independent again.

Do not commit credentials, private manuscripts, commercial data, undocumented descriptor modifications or newly discovered results as replacements for historical results. Check data redistribution terms before uploading new measurements.

Run the unit tests and numerical verifier before submitting a pull request. Describe changes to preprocessing or model-library defaults explicitly, even if the resulting scores improve.
