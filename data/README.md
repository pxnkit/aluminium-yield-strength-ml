# Dataset contract

The CSVs are deliberately kept separate so their numerical contents and historical row order remain unchanged. Never join them after independently sorting either file.

| File | Rows | Contents |
|---|---:|---|
| `al_data.csv` | 1,154 | Local source table: composition, processing, strength, elongation and source-provided class |
| `descriptors_with_target.csv` | 1,045 | 51 supplied numerical descriptors; `y` is yield strength in MPa |
| `readyatomicdataset.csv` | 1,045 | 25 elemental concentrations in atomic percent, processing label and yield strength in MPa |
| `split_manifest_seed55.csv` | 1,045 | Zero-based aligned row index, proxy group, processing, target and historical partition |

## Filtering and alignment

The local source table contains 109 missing yield strengths. Removing those records reproduces the target and cleaned-processing sequence of the 1,045 supervised rows exactly; the audit checks this rather than inferring it from the row count. Tensile strength, elongation and the source-provided `class` are **not** prediction inputs.

The prepared atomic concentrations sum to 100% per row. Their upstream conversion and descriptor-generation provenance are distinct from this repository's numerical alignment checks. This release does not independently reproduce all elemental-property lookups, first-principles calculations or descriptor derivations.

The 25 supplied elements are Ag, Al, B, Be, Bi, Cd, Co, Cr, Cu, Er, Eu, Fe, Ga, Li, Mg, Mn, Ni, Pb, Sc, Si, Sn, Ti, V, Zn and Zr. Constant columns are retained to reproduce the supplied input contract; their Pearson correlation is undefined, not zero.

## Processing labels and groups

Whitespace is normalized and `Strain Harderned (Hard)` / `Strain Hardened (Hard)` are mapped to `Strain hardened`. This gives nine processing classes. Processing is categorical: the labels do not encode a numerical ranking of treatment intensity.

A group is the concatenation of the 51 descriptors rounded to six decimal places and the cleaned processing label. The resulting 543 groups are **input-representation proxies**, not verified independent alloy identities. All occurrences of a group stay together in a split. Records with the same composition but different processing can still occupy different groups.

The historical split contains 838/103/104 rows and 434/54/55 groups. The `test` label in the saved manifest names the historical holdout; it must not be interpreted as an untouched or external test set. Development comparisons use only the `train` records.

## Descriptor names

Machine-readable input names are preserved verbatim to avoid a mismatch with fitted models. The supplied blocks include atomic-size (`AS_*`, `ASD`), electronic (`VEC_*`, `EN_*`), solid-angle (`WSMALL`, `WLARGE`, `THETA`), lattice-misfit (`d_*`), phase-volume (`s_*`), modulus-mismatch (`g_*`), tensor (`e_*`) and scalar-misfit (`m1_*`, `m2_*`) quantities. These family labels are contextual, not a substitute for a verified generation specification. Do not infer a new formula from a renamed figure label.

The compact reproduction uses 12 numerical columns, **plus** processing: `VEC_var`, `AS_deltaAl`, `EN_deltaAl`, `ASD`, `VEC_deltaAl`, `EN_var`, `s_avg2`, `d_avg2`, `m2_min`, `d_avg`, `d_var`, `WLARGE`.

See [the attribution and reuse terms](../DATA_LICENSE.md) before redistributing the data.
