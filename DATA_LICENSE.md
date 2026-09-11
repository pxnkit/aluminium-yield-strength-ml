# Data sources, attribution and reuse

## Experimental source

Bhat, Ninad; Barnard, Amanda; Birbilis, Nick (2023). *Aluminium alloy dataset for supervised learning*, version 1. Mendeley Data. DOI: [10.17632/b6br4yk6r3.1](https://doi.org/10.17632/b6br4yk6r3.1).

The [publisher's dataset page](https://data.mendeley.com/datasets/b6br4yk6r3/1) identifies the license as [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Retain attribution, link to the license, and identify changes when reusing these data. No endorsement by the source authors is implied.

`data/al_data.csv` is the local 1,154-row source table used by this project; it is not represented as a newly downloaded, byte-identical copy of the publisher's original file. It includes an exported row index. The original publisher remains the authoritative source.

`data/readyatomicdataset.csv` is a processed derivative: records without yield strength are excluded and elemental concentrations are supplied as atomic percentages rather than the source table's weight-fraction representation. The processing-label normalization is applied in the scripts, not silently written back into this file. These source-derived data retain the CC BY 4.0 attribution above. The published processing history is described in [data/README.md](data/README.md).

## Project-specific descriptors and outputs

`data/descriptors_with_target.csv` contains project-specific, co-developed descriptors and source-derived target values. It is shared here as the supplied numerical input for reproducibility. The upstream DFT/CALPHAD/property-generation implementation is not part of this release. **The software MIT license does not grant a separate reuse license for the co-developed descriptor table or imply ownership of the underlying calculations.** Request clarification from the repository maintainer before redistributing these descriptors under a new license.

Split manifests, prediction tables and figures are project outputs, not new independent experimental measurements. Their inclusion does not change the licensing or attribution requirements of the source data. No journal typesetting, private manuscript, correspondence, commercial database export or MatWeb datasheet is included.

## Citation

Cite the original dataset when using its measurements and cite this repository when using its analysis code. Do not cite the software maintainer as the creator of the experimental dataset. See [CITATION.cff](CITATION.cff) and [docs/references.bib](docs/references.bib).
