# Contributing

- **Report a problem**: open an issue with the smallest recipe that shows it, the full error, and the output of `pip list`.
- **Ask for a feature**: describe the structure you need and the rule that cannot be written today.
- **Change the code**: install with `pip install -e ".[test]"`, add a test that fails without your change, and run `pytest` and `ruff check src tests`.
  Where possible, a test should check the result without calling the code under test.
- **Change the manual**: the pages are in `docs/manual`. `python docs/manual/run_examples.py` checks the printed output of every example,
  and `--update` refreshes it.
