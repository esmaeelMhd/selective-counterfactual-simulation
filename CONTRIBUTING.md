# Contributing

Keep contributions focused on benchmark correctness, reproducible experiments, simulator adapters, and fast unit tests.

## Development checks

Before opening a pull request, run:

```bash
pytest -q
python examples/custom_model_example.py --output results/custom_model_example
```

## Hygiene

Do not commit credentials, private datasets, local caches, or generated scratch outputs. Describe what changed and which test commands passed in the PR description.
