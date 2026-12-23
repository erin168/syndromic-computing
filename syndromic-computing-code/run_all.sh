#!/usr/bin/env bash
# Reproduce every number and figure of the manuscript from the data in data/.
# Run from the repository root:  bash run_all.sh
set -euo pipefail
export PYTHONPATH="$(pwd)/analysis:$(pwd)/figures:${PYTHONPATH:-}"
mkdir -p results

echo "== Survey counts (Box 1, Fig. 1-2, text) =="
python analysis/survey_counts.py data results

echo "== Grammar test in simulation (Fig. 4a-c) =="
python analysis/grammar_simulation.py results

echo "== Grammar test on CAV data (Fig. 4d-f, Box 3)  ~5-15 min =="
python analysis/cav_grammar_test.py data/cav.csv results

echo "== Observation model (Fig. 4g)  ~10-30 min =="
python analysis/cav_observation_model.py data/cav.csv results

echo "== Sensitivity of the CAV test (Box 3)  ~20-60 min =="
python analysis/cav_sensitivity.py data/cav.csv results

echo "== Simulation controls (Supplementary Table 8) =="
python analysis/grammar_simulation_replicates.py results

echo "== CAV robustness: plausible subset, hard constraints, piecewise (Supplementary Table 8)  ~45 min =="
python analysis/cav_robustness.py data/cav.csv results

echo "== CAV grammar test under misclassification (Supplementary Table 8)  ~45 min =="
python analysis/cav_hmm_grammar_test.py data/cav.csv results

echo "== Level-3 interaction in simulation (Supplementary Fig. 4) =="
python analysis/theta_simulation.py results

echo "== Figures =="
cd figures
python fig1_literature.py ../data/literature_list_2026.csv ../results/fig_literature
python fig2_evidence.py ../data/coding_sheet.csv ../results/fig_evidence_map
python fig3_framework.py ../results/fig_framework
python fig4_grammar.py ../results/fig_grammar ../results
python supp_fig1_timeline.py ../data/coding_sheet.csv ../results/fig_timeline
python supp_fig2_landscape.py ../results
python supp_fig3_contrast.py ../results
python supp_fig4_theta.py ../results/theta_simulation.json ../results/fig_theta
echo "Done: see results/"
