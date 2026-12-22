# Code and data release plan

## Recommended repositories

Use GitHub for source code, small configuration files, manifests, and interface
examples. Use a versioned research-data archive such as Zenodo for synthetic
train/validation/test arrays, pretrained weights, and large synthetic results.
No Sanjiacun field observations are included. Link the GitHub release and data
DOI in both directions.

## Release order

1. Refactor and validate all source code locally.
2. Freeze deterministic train, validation, and test manifests.
3. Rerun model generation, finite-difference simulation, and feature extraction
   in a clean release directory.
4. Verify file counts, shapes, units, split disjointness, and SHA-256 checksums.
5. Confirm that no field records, station CSV files, precise coordinates, or
   processed field derivatives are present.
6. Upload the synthetic datasets to the data archive.
7. Insert the archive DOI and checksums into the GitHub documentation.
8. Create the public GitHub repository and publish a matching `v1.0.0` release.

## What to release where

- **GitHub:** source code, configuration files, split manifests, checksums,
  metadata templates, and one small synthetic example.
- **Versioned data archive (recommended: Zenodo):** the complete synthetic
  training, validation, and test sets, trained weights, and large synthetic
  derived results.
- **GitHub release notes and README:** the archive DOI, archive version, exact
  Git commit, and SHA-256 checksums.

Do not upload the complete datasets before the generation pipeline has passed a
clean-environment rerun. Otherwise, a later correction to the generator or the
split can make the published code and data inconsistent.

## Sanjiacun field-data exclusion

The public release does not contain original station records, CSV exports,
coordinate tables, virtual-source records, field feature arrays, or other
derived files that could disclose the observations or precise site geometry.
Field-processing code remains available for methodological transparency, but
users must supply their own authorized observations.

## Synthetic data release

Archive train, validation, and test subsets with immutable manifests. Each
manifest should contain model identifiers, relative feature paths, relative
label paths, split name, file size, and SHA-256 checksum. Never reconstruct the
split from directory order after publication.

