# Weighted iterative soup: runbook for the test stage

Branch: the run branch named in the hand-over message (code commits on top of `main` 8297cf4e).

## What runs
`run_weighted_soup.py` trains the iterative soup (Deep CORAL + DANN + DSAN, merged every epoch and every
mini-batch) with a weight vector w = (w_CORAL, w_DANN, w_DSAN) in the averaging step instead of fixed 1/3.
The branch hyperparameters are the DEV selection 73 / 33 / 13 (as `results/hp_tuned_dev_risk`).

Weight points (11 in total):
- **C3 grid:** 10 points in steps of 1/6 without zero shares: permutations of (4,1,1)/6, (3,2,1)/6 and
  (2,2,2)/6. `w_2-2-2` is the uniform reference. Folder names give the shares in sixths, e.g. `w_4-1-1`.
- **C2:** one point fixed beforehand from SHOT's information-maximization score of the finished single-method
  models on target train (no labels). Already computed from all 6 transfers x 5 seeds and committed:
  `results/weighted_soup_dev_risk/c2_weights.json` = (0.294, 0.370, 0.337), folder `w_c2_0.294-0.370-0.337`.
  If the file were missing, the script would compute it from `results/hp_tuned_dev_risk/<method>/` and train
  any missing single-method checkpoint first.

After every soup run the script stores label-free criteria (`criteria.json`: DEV risk, source-val CE, SHOT
score). At the end `make_weighted_soup_tables.py` picks the most stable grid point label-free (DEV, MRR over
transfers) and writes the report tables to `results/weighted_soup_dev_risk/tables/`.

## Commands
Prerequisites: the source-only checkpoints of seeds 52 and 100 (`models/`, `results/source_only/seed_100/`)
and, for the single-model rows of the report, `results/hp_tuned_dev_risk/<method>/seed_*/`. The working tree
must be clean (`clean_commit`).

```bash
git fetch origin
git checkout <run branch>
python -m unittest tests.test_weighted_soup tests.test_iterative_soup
```

Test stage (2 transfers PAMAP2_to_RealWorld and MHEALTH_to_PAMAP2 x 2 seeds 52/100, 11 points, both
frequencies = 88 soup runs; about 1.8 h at the T9 timings of ~70 s per soup run):

```bash
python run_weighted_soup.py --stage test --device cuda
```

Faster first look (one seed, 44 runs, ~55 min):

```bash
python run_weighted_soup.py --stage test --seeds 52 --device cuda
```

Full stage (6 transfers x 5 seeds = 660 soup runs, roughly 13 h):

```bash
python run_weighted_soup.py --stage full --device cuda
```

Finished runs are skipped, so an interrupted run can be restarted with the same command. Tables only:

```bash
python make_weighted_soup_tables.py --root results/weighted_soup_dev_risk
```

## What to send back
`results/weighted_soup_dev_risk/` without `*.pt` (tables, `criteria.json`, `config.json`, predictions), plus the
console log.
