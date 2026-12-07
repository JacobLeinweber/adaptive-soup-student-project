# Soup hyperparameter search (joint grid w x HP): runbook

Prerequisite: the weighted soup run (`run_weighted_soup.py --stage full`) is finished and its tables exist
(`python make_weighted_soup_tables.py --root results/weighted_soup_dev_risk`). The search takes the weight
point chosen there by DEV (`best`) together with uniform and C2.

## What runs
`run_soup_hp_search.py` trains the iterative soup for every combination of
- weight point w: uniform, C2 (0.294 / 0.370 / 0.337), best grid point by DEV from the weighted soup run,
- learning-rate factor 0.5 / 1 / 2 on the DEV learning rate of every method (73 / 33 / 13),
- alignment-weight factor 0.5 / 1 / 2 on the DEV alignment weight of every method,

source CE weight fixed: 3 x 3 x 3 = 27 combinations. Factor 1 / 1 with uniform w is the reference (`w_2-2-2__lr1_al1`).
One merging frequency per call. Folder per combination: `results/soup_hp_search_dev_risk/<w>__lr<f>_al<f>/`.

## Commands
```bash
git fetch origin
git checkout <run branch>
python -m unittest tests.test_soup_hp tests.test_weighted_soup tests.test_iterative_soup
```

1. Test stage, 27 combinations x 2 transfers x seed 52 = 54 soup runs (about 1 h at ~70 s per run):
```bash
python run_soup_hp_search.py --stage test --merge-frequency minibatch --device cuda
```
2. Search, 27 combinations x 6 cross-dataset transfers x seed 52 = 162 runs; the 54 test runs are reused, so
108 new runs (about 2.1 h):
```bash
python run_soup_hp_search.py --stage search --merge-frequency minibatch --device cuda
```
3. Final, the combination chosen by DEV (MRR over transfers) and the reference with seeds 100, 445, 545, 881
= 48 runs (about 0.9 h):
```bash
python run_soup_hp_search.py --stage final --merge-frequency minibatch --device cuda
```
The frequency (`minibatch` or `epoch`) is the one we agree on after the weighted soup run. Finished runs are
skipped, so an interrupted stage can be restarted with the same command. Tables only:
```bash
python make_soup_hp_search_tables.py --root results/soup_hp_search_dev_risk
```

## What to send back
`results/soup_hp_search_dev_risk/` without `*.pt` (tables, `plan_*.json`, `criteria.json`, `config.json`,
predictions), plus the console log.
