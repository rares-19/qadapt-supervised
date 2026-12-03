# Do we need RL to tune quantum dots?

Mini-project on *Action-Factored Multi-Agent Reinforcement Learning for Scalable Quantum Device Tuning*
(De Nicolo et al., arXiv:2607.09422): option **Quantum Control RL**.

QADAPT trains its gate agents with PPO and discount factor γ = 0, so every step is an independent decision.
In simulation the target is known, so the same decision can also be learned with supervised regression.
This repo rebuilds the QADAPT loop on a simulated double quantum dot (QArray) and compares a supervised CNN
with PPO (physical and virtual gates) and classical baselines, on the same unseen devices.

**Main result:** the supervised CNN matches PPO (96–100 % of episodes within 0.4 V of the target, in 3 scans)
with ~5× less training data; Nelder–Mead needs 19 scans. Robustness to unseen, stronger cross-talk is the open
problem, and widening the training data is the cheapest lever.

**Full report:** [`notebooks/report.ipynb`](notebooks/report.ipynb)

## Layout

| Path | Content |
|---|---|
| `src/qdtune/config.py` | all constants, with the paper table they come from |
| `src/qdtune/device.py` | randomised charge-sensed double dot on top of QArray |
| `src/qdtune/lake.py` | CSD lake: sharded images, Parquet catalogue, Croissant metadata |
| `src/qdtune/models.py` | shared CNN encoder, supervised and PPO heads |
| `src/qdtune/train_supervised.py`, `ppo.py` | the two training methods |
| `src/qdtune/evaluate.py` | closed-loop evaluation and baselines |
| `scripts/` | one script per stage |
| `results/` | trained models, result tables, figures |

## Reproduce

```bash
uv venv -p 3.11                      # QArray needs Python 3.11
.venv\Scripts\activate               # macOS/Linux: source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .

python scripts/build_lake.py         # 30k simulated CSDs, ~5 min
python scripts/train_supervised.py   # ~8 min on CPU
python scripts/train_ppo.py physical # ~35 min each
python scripts/train_ppo.py virtual
python scripts/evaluate.py           # test + out-of-distribution devices
python scripts/data_centric.py       # wider lake + retrain supervised
python scripts/learning_curve.py
python scripts/make_figures.py
```

Trained models and results are included in `results/`, so the report can be read without re-running anything.