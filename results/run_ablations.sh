cd "/d/adi personal/papers/Bosch/ev"
python -u scripts/run_ablation.py groups --seeds 0 --methods IsolationForest LOF
python -u scripts/run_ablation.py contamination --seeds 0 1 2
python -u scripts/run_ablation.py onboarding --seeds 0
python -u scripts/run_ablation.py context --seeds 0
python -u scripts/run_ablation.py hutchinson --seeds 0
echo ALL_ABLATIONS_DONE
