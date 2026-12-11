#!/bin/sh
# Reproduces every number, figure and table from a clean checkout (about 5 minutes on 4 cores).
# Run from the repository root:  ./run_all.sh
# The order matters: each step reads the files written by the steps before it.
# The printed output of each step is saved in logs/.
set -e
cd "$(dirname "$0")"
mkdir -p logs results figures tables

python scripts/repro_stanford.py        > logs/step0_stanford_output.txt
python scripts/region.py                > logs/step0_region_output.txt
python scripts/linearize.py             > logs/step1_output.txt
python scripts/design_controllers.py    > logs/step2_output.txt
python scripts/design_pid.py            > logs/step3_pid_output.txt
python scripts/run_scenarios.py         > logs/step4_output.txt
python scripts/robustness.py            > logs/step4_mu_sweep_output.txt
python scripts/frequency.py             > logs/step5_frequency_output.txt
python scripts/make_figures.py          > logs/step5_tables_output.txt
python scripts/eig_sweep.py             > logs/step6_eig_sweep_output.txt
python scripts/export_viewer.py
python scripts/build_viewer.py

# Optional, slower (run from the repository root):
#   python scripts/roa.py > logs/step7_roa_output.txt                                   region of attraction, about 4 minutes
#   python scripts/stanford_true_state.py > logs/step8_stanford_true_state_output.txt   needs roa.py first
#   python scripts/animate_demo.py                                                      demo video, about 3 minutes, needs ffmpeg
