<!-- Written by Euron Code after each task. It is rewritten automatically: put your own rules in
     another file in .euron/rules/. -->

# Learned in this project

- Tests: `source .venv/bin/activate && python -m pytest tests/ --ignore=tests/test_api.py --ignore=tests/test_prompts.py -v 2>&1 …` works here (passed 5x, last 2026-11-12). Use it to verify changes.
- Tests: `source .venv/bin/activate && python -m pytest tests/ --ignore=tests/test_api.py --ignore=tests/test_prompts.py -v --tb=…` works here (passed 3x, last 2026-11-12). Use it to verify changes.

## Security (from .euron/security/assessment.md)
- This code base has had: api token in the code (SEC003). Revoke/rotate the token and read it from an environment variable (keep .env out of git). Do not add more; fix the existing ones when you touch those files.
