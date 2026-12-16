# Contributing to Midhra

Bug reports, merge failures and pull requests are all welcome.

## Contributor License Agreement

Before your first pull request can be merged, please read the [Contributor License Agreement](CLA.md) and add this line to the pull request description:

> I have read the Contributor License Agreement in CLA.md and I agree to its terms.

You keep the copyright in your work. The agreement lets the project be offered under the AGPL-3.0 and under commercial licenses.

## Reporting a bad merge

A merge that passed your tests but changed behaviour is the most useful bug report Midhra can get. Please include:

- the two functions Midhra merged (from `git diff`),
- the language and the test command you used,
- the model and `judge_model` from `.midhra/config.toml`.

## Development

```sh
pip install -e '.[dev]'
pytest
```

Every change needs a test. Adding a language is one `LanguageSpec` in `src/midhra/languages.py`, a fixture in `tests/fixtures/`, and its expected functions in `tests/test_languages.py`.

Keep pull requests small and focused on one change, and describe what it changes and why.
