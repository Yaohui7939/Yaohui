
OPCDET_ROOT ?= $(HOME)/OpenPCDet
PY := python

.PHONY: check collect infos train_pp train_prcnn eval plots all

check:
	$(PY) carla_env_check_v2.py --auto-host --json carla_env_report.json

collect:
	$(PY) scripts/collect_carla.py --out ./data/raw --fps 10 --sample-every 3 --segments-per-cond 5 --frames-per-seg 40 --town Town10HD_Opt --host $${CARLA_HOST:-172.20.32.1} --port 2000 --seed 123

infos:
	$(PY) scripts/build_custom_infos.py --raw ./data/raw --out ./data/custom_infos --val-ratio 0.10 --by-scene

train_pp:
	bash training/train_pointpillars.sh

train_prcnn:
	bash training/train_pointrcnn.sh

eval:
	$(PY) training/eval_all.py

plots:
	$(PY) plots/plot_robustness.py --metrics ./reports/metrics.csv --out ./reports/robustness.png
	$(PY) plots/plot_speed_accuracy.py --metrics ./reports/metrics.csv --out ./reports/speed_accuracy.png

all: check collect infos train_pp train_prcnn eval plots
