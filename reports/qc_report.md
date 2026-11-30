# QC report — SFARI_EEG resting state

## Inclusion by group

| group       |   ok |   too_little_clean_data |
|:------------|-----:|------------------------:|
| ASD         |   57 |                       6 |
| ASD SIBLING |   25 |                       1 |
| TD          |   40 |                       0 |

## Included children: demographics and data quality

| group       |   n |   male |   female |   age_mean |   age_sd |   fsiq_mean |   clean_sec_mean |   bad_chan_mean |   ica_removed_mean |
|:------------|----:|-------:|---------:|-----------:|---------:|------------:|-----------------:|----------------:|-------------------:|
| ASD         |  57 |     44 |       13 |      10.78 |     1.49 |       94.74 |           292.84 |            3.23 |               4.44 |
| ASD SIBLING |  25 |     10 |       15 |      10.63 |     1.44 |      102.71 |           343.52 |            2.96 |               4.24 |
| TD          |  40 |     20 |       20 |      10.51 |     1.78 |      104.37 |           309.7  |            3.15 |               4.03 |

## Confound checks, ASD vs TD (included only)

- **Sex**: chi2=6.58, p=0.0103  → if p<0.05 the classifier can learn sex; use sex-stratified splits AND report a sex-only baseline.
- **age**: Mann-Whitney p=0.6467 (ASD median 10.80, TD median 10.85)
- **fsiq**: Mann-Whitney p=0.0255 (ASD median 96.00, TD median 102.50)
- **clean_seconds**: Mann-Whitney p=0.1006 (ASD median 302.00, TD median 326.00)
- **n_bad_channels**: Mann-Whitney p=0.7532 (ASD median 3.00, TD median 3.00)
- **n_ica_removed**: Mann-Whitney p=0.2184 (ASD median 4.00, TD median 3.00)

Any p<0.05 above is a confound a model could exploit; mention it in every paper's limitations.
