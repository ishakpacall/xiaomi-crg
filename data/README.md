# Data

The dataset analysed in the paper contains 1,006 records of 28-day cylinder compressive strength compiled by the
authors from 65 published studies. It is not distributed with this repository and is available from the corresponding
author on reasonable request.

## Expected file

`data/scm_concrete.xlsx`, first worksheet:

- Excel row 1: free text (ignored).
- Excel row 2: column names.
- Excel rows 3 onwards: one record per row, no missing values, strictly positive strength.

| Column | Unit |
|---|---|
| Mix ID | text |
| Cement | kg m⁻³ |
| Water | kg m⁻³ |
| Coarse aggregate | kg m⁻³ |
| Fine aggregate | kg m⁻³ |
| Fly ash (FA) | kg m⁻³ |
| Silica fume (SF) | kg m⁻³ |
| Ground granulated blast-furnace slag (GGBFS) | kg m⁻³ |
| Superplasticizer (SP) | kg m⁻³ |
| Cylinder compressive strength | MPa |

Records with identical values in the eight dosage columns form one composition group; all grouped splits keep a
group on one side.

## Synthetic data

`python data/make_synthetic_data.py` writes a file in this layout with random mixtures, so that every stage of the
pipeline can be run. The synthetic strengths follow a simple water-to-binder relation and carry no information about
real concrete.

## Optional source metadata

`source_metadata_template.csv` shows the optional side file for a source-based grouping design (`excel_row` and a
source identifier for every record). It was not available for the analyses reported in the paper.
