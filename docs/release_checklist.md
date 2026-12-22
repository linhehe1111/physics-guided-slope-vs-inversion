# Public release checklist

## Included in the data archive

- synthetic training features and labels: 1,400 models;
- synthetic validation features and labels: 400 models;
- synthetic test features and labels: 200 models;
- fixed split manifest;
- physics-observation statistics estimated from the training subset;
- dataset metadata and SHA-256 release manifest;
- optionally, pretrained weights and selected synthetic predictions.

## Explicitly excluded

- all original Sanjiacun seismic records;
- the seven station CSV exports;
- station coordinate files and precise site geometry;
- processed Sanjiacun virtual-source records;
- derived Sanjiacun 7 by 7 by 40 feature files;
- any field-data derivative that could disclose the observations or precise
  acquisition geometry.

The field-processing source code remains in the repository for methodological
transparency and can be applied by authorized users to their own data.

## Before creating the archive

1. Freeze the train, validation, and test directories.
2. Confirm counts of 1,400, 400, and 200 models.
3. Complete `data/synthetic_dataset_metadata.template.yaml`.
4. Run `scripts/create_release_manifest.py` on the final archive directory.
5. Place the generated CSV and JSON beside the dataset metadata.
6. Inspect the archive manually for excluded field files and private paths.
7. Confirm that the data license is recorded as CC BY 4.0.
8. Upload the three archives, metadata package, and checksum file to the draft
   GitHub Release.

## Before creating the GitHub release

1. Confirm that the MIT source-code `LICENSE` is present.
2. Complete the citation metadata with real author and repository information.
3. Insert the GitHub Release version and dataset license into `README.md`.
4. Record the exact Git commit in the dataset metadata.
5. Create a `v1.0.0` Git tag matching the data archive version.
