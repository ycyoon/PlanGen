# PlanGen

PlanGen tests how compressed text affects next-token prediction and question
answering. For retrieval, reader training, scoring and question selection, see
the [QA setup and commands](qa/README.md).

## Quick start

From the repository root, run the smoke test with Python 3.12 and Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/smoke_test.sh
```

Each run recreates `data/smoke/` and `runs/smoke/`. Look for
`SMOKE_CHECKS_PASS` in the output and the results in `runs/smoke/`.
