# Title/abstract eligibility criteria (written down before the second screening pass)

These are the criteria the first screener applied. They were made explicit here **after** the first pass and
**before** the second pass, and are given verbatim to the second screener. Disclose this order.

**INCLUDE** a record only if all hold:
1. Primary research study (journal article, conference paper, preprint or thesis that reports its own results).
2. Builds or evaluates a machine-learning or statistical classifier.
3. Target is glioma grade as lower-grade glioma (LGG) vs glioblastoma (GBM), or an equivalent low- vs high-grade split.
4. Input features are clinical variables and/or gene-mutation status from TCGA (including the public "Glioma Grading Clinical
   and Mutation Features" dataset derived from TCGA, any version), alone or together with other cohorts.

**EXCLUDE** if any holds:
- E1 input is imaging (MRI, CT, PET, radiomics, histopathology slides);
- E2 input is gene expression, methylation, copy-number or other omics profiles rather than the clinical-mutation table,
  or the outcome is survival / prognosis;
- E3 different prediction task (IDH status, molecular subtype, tumour type across cancers, segmentation);
- E4 different dataset (not TCGA-derived clinical-mutation features);
- E5 not a primary study (review, editorial, erratum, supplementary-material record, dataset record).

**UNCERTAIN** if the title and abstract do not allow a decision (e.g. no abstract, or the input data are not stated).
Uncertain records go to full-text assessment.
