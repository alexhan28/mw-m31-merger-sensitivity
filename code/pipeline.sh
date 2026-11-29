#!/bin/bash
# Runs stages 2-5 sequentially; logs in ../logs
cd "$(dirname "$0")"
set -x
python3 run_exactdraw.py   > ../logs/exactdraw.log 2>&1
python3 run_systematics.py > ../logs/systematics.log 2>&1
python3 run_shapley.py     > ../logs/shapley.log 2>&1
python3 run_sobol.py S25 13 > ../logs/sobol_S25.log 2>&1
python3 run_sobol.py W26 13 > ../logs/sobol_W26.log 2>&1
python3 run_emulator.py W26 150000 > ../logs/emulator_W26.log 2>&1
python3 run_emulator.py S25 150000 > ../logs/emulator_S25.log 2>&1
echo DONE
