# NutriAgent public release

NutriAgent is a specialist-routed multi-agent system for layer-hen nutrition question answering. This repository provides the source code, configuration, prompts, and the 54-query evaluation set and 195-query candidate pool in JSON and plain-text formats.

## Contents

- `src/` — agents, tools, retrieval, evaluation, and runtime code
- `config/` — model and experiment configuration
- `queries/layer/` — the two query sets in JSON and plain text
- `DATA_ACCESS.md` — data availability and access conditions
- `REPRODUCTION.md` — environment and command reference

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python main.py --check-config
```

See `REPRODUCTION.md` for query and evaluation commands.

## Data and license

Code is released under the MIT License. The repository contains code and query data only; see `DATA_ACCESS.md` for data availability and licensing conditions.

## Citation

If you use this repository, please cite the associated NutriAgent manuscript.
