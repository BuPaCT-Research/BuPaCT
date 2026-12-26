# BuPaCT controller

Budget Pacing With Contact and Trust Awareness (BuPaCT) for vehicular federated learning. This package contains the online controller, the participation ledger, and the closed forms of the paper.

## Install and test
Python 3.9 or later with NumPy.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

Run both commands from this folder. The 13 tests take about one second.

## Use
```python
from bupact import Controller, RoundState, Update

controller = Controller(n_vehicles=24, n_units=4, n_rounds=60)
plan = controller.plan(state)            # state is a RoundState
aggregate = controller.aggregate(updates)  # list of Update, returns None if empty
```

Create one controller per episode and call `plan` and `aggregate` once per round. `plan` returns the serving unit (-1 if not requested), bandwidth in Hz, kept fraction, bits per entry, and noise multiplier for each vehicle. The caller applies `BudgetGate`, transmits the updates, limits the aggregate norm to 0.75, and scales it by 0.36, as in the paper. `tests/fixture.py` shows a complete loop with synthetic vectors. Public calls reject malformed, nonfinite, or out-of-range input before they change any state.

| File | Content |
|---|---|
| `bupact/controller.py` | admission, pacing, bandwidth, payload, screen, trust, aggregation |
| `bupact/ledger.py` | charge, budget, and budget gate |
| `bupact/analysis.py` | upload limit, capacity ratio, exhaustion bounds, loss probability |

## Fidelity
The code is a clean reimplementation with the constants used in the reported experiments. `tests/golden.json` holds decisions and aggregates of the original experiment controller on synthetic inputs. The tests require identical admissions and bit widths and agreement of the other values to a relative tolerance of 1e-8. The switches `use_pacing`, `use_trust`, and `use_screen` reproduce three component changes of the paper.

## Scope and limits
- The simulator, road networks, comparison policies, trained weights, and experiment outputs are not included, so the package does not reproduce the tables by itself.
- The ledger is a participation constraint. It does not provide differential privacy for transmitted updates.
- The bandwidth step is optimal for a surrogate with fixed spectral efficiency, not for loss probability or accuracy.
- In the reported simulations, two of 16 repeated nominal episodes failed although all honest vehicles stayed eligible and about 2% of uploads were lost. Do not use the rule as a safety mechanism.
- No license has been selected yet.
