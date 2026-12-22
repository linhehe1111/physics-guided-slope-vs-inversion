# Code and data release plan

## Recommended repositories

Use GitHub for source code, configuration files, manifests, interface examples,
and versioned Release assets. The synthetic train/validation/test arrays are
distributed as separate assets in release `v1.0.0`; no external data repository
or DOI is required. No Sanjiacun field observations are included.

## Release order

1. Refactor and validate all source code locally.
2. Freeze deterministic train, validation, and test manifests.
3. Rerun model generation, finite-difference simulation, and feature extraction
   in a clean release directory.
4. Verify file counts, shapes, units, split disjointness, and SHA-256 checksums.
5. Confirm that no field records, station CSV files, precise coordinates, or
   processed field derivatives are present.
6. Upload the synthetic dataset archives to the draft GitHub Release.
7. Insert the release URL and checksums into the GitHub documentation.
8. Create the public GitHub repository and publish a matching `v1.0.0` release.

## What to release where

- **GitHub:** source code, configuration files, split manifests, checksums,
  metadata templates, and one small synthetic example.
- **GitHub Release assets:** the complete synthetic training, validation, and
  test sets, metadata package, and SHA-256 checksum file.
- **GitHub release notes and README:** the dataset version, exact Git commit,
  license, and SHA-256 checksum instructions.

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

