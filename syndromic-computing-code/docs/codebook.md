# Coding manual for the structured coded sample

Version 1.0, 17 December 2026. This manual operationalizes the dimensions of Box 1 of
"Syndromic computing of evolving patient states in medical artificial intelligence".
A second coder should read this manual, then code each study from its full text (or,
where the full text is not accessible, from the abstract and say so in `source`),
without consulting the first coder's codes, the manuscript's description of the study
or the other coder.

Code what the study itself did and reported, not what it might permit or what later
work did. When two codes seem to fit, apply the decision rules below in order; if a
case is still unclear, choose the more conservative code (the one lower in the list)
and set `conf` to `medium`.

## 1. `state`: kind of intermediate state

| Code | Definition | Examples |
|---|---|---|
| `named` | States defined before the analysis by clinical criteria, a staging system or a theory (including TCM patterns and theoretical states such as "pre-disease"). | Heart-failure haemodynamic profiles; CIN grades; ZHENG patterns; ICU/ventilated/discharged states |
| `derived` | States discovered from data (clustering, mixture models, SuStaIn subtypes) and then given a clinical interpretation or label. | Sepsis phenotypes alpha-delta; diabetes clusters; MRI-based MS subtypes |
| `latent` | States or representations learned from data that are not mapped to clinically named categories (hidden states, embeddings, uninterpreted clusters). | HMM hidden states; 750 k-means states of an MDP; deep features |

Rule 1a. Clusters that the authors name and characterize clinically are `derived`;
clusters used only as computational units are `latent`.

## 2. `valid`: state validation beyond the training data

| Code | Definition |
|---|---|
| `treat` | The study shows empirically that the effect of a treatment differs between states (for example a significant state-by-treatment interaction in trial data). Simulation alone does not qualify. |
| `outcome` | States are replicated in an independent cohort, or are associated with outcomes, diagnoses or criteria that were not used to derive them. |
| `none` | Validation is internal only (model fit, stability, held-out predictive accuracy of the model itself, agreement with the labels it was trained on), or absent. |

Rule 2a. Use the highest level reached: `treat` > `outcome` > `none`.
Rule 2b. Validation of a policy or a predictor built on the states is not validation of
the states.

## 3. `long`: repeated assessment

`Y` if the same patients are assessed at more than one time point and the analysis uses
those repeated assessments to assign, update or track states (or the measurements that
define them). `N` if states are assigned once (for example at admission or baseline),
even if outcomes are followed up later, or if time points come from different
individuals.

## 4. `trans`: transition structure

| Code | Definition |
|---|---|
| `none` | No transitions between states are reported. |
| `descriptive` | Transitions are counted, illustrated or summarized (for example transition rates pooled by meta-analysis), but no transition model is fitted. |
| `learned` | A transition model is estimated and its structure is learned from data, or only generic constraints are imposed on learned states (for example monotone ordering of latent stages). |
| `compared` | As `learned`, and alternative structures or numbers of states are compared formally. |
| `prespec` | The set of permitted transitions between named states is fixed by the investigators before fitting, from clinical knowledge or natural history. |
| `tested` | As `prespec`, and the prespecified structure is tested against alternative structures of matched complexity. |

Rule 4a. Sensitivity analyses that change state definitions or data handling, not the
set of permitted transitions, do not make a study `compared` or `tested`.

## 5. `interv`: treatment in the dynamics

`Y` if a treatment or action enters the dynamic model as an input that changes states or
transition probabilities (for example an MDP action or an input-output HMM). `N` if
treatment appears only as a state, as a censoring event, as a study-level moderator in a
meta-regression or not at all.

## 6. `prox`: proximity to a transition

`Y` if the study estimates how close an individual or system is to a state transition
from within-system signals (early-warning indicators, critical slowing down, dynamical
network biomarkers or entropy scores). `N` for ordinary risk prediction of an outcome.

## 7. `conf`: coder confidence

`high` if the code follows directly from the text; `medium` if a decision rule had to be
applied to an unclear report, or only the abstract was available.

## 8. Agreement

Agreement between coders is reported per dimension as percentage agreement and Cohen's
kappa (unweighted), with a bootstrap 95% interval over studies. Disagreements are
resolved by discussion and the resolved codes are used in the analyses; the original
independent codes are kept.
