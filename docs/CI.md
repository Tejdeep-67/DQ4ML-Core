# Using dq4ml in CI

## GitHub Action

```yaml
# .github/workflows/data-quality.yml
name: Data quality
on:
  pull_request:
    paths: ["data/**"]
jobs:
  dq:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - id: dq
        uses: Tejdeep-67/DQ4ML-Core@main          # pin a tag or commit once you have one
        with:
          file: data/train.csv
          target: label
          reference: data/last_release.csv         # optional: adds the drift checks
          fail-under: "80"                         # optional gates
          fail-on: error
      - run: echo "score ${{ steps.dq.outputs.score }} (grade ${{ steps.dq.outputs.grade }})"
```

What it does: installs the package from the action's own checkout, runs `dq4ml check`, writes GitHub **annotations** for each finding (on the data file), appends the Markdown report to the
**job summary**, uploads `report.json`, `report.md` and `report.html` as the `dq4ml-report` artifact (even when the gate fails), sets the outputs
`score`, `grade`, `errors`, `warnings`, `report-dir`, and then fails the job if the gate is not met.

Inputs: `file` (required), `target`, `reference`, `fail-under`, `fail-on`, `plugin` (comma-separated), `skip`, `fast`, `config`, `python-version`, `upload-report`, `report-dir`.

Ready-made workflows live in [`docs/examples/workflows/`](examples/workflows/): `data-quality.yml` runs the action on the bundled Breast Cancer sample and `ci.yml` runs the test suites. They are kept here rather than in `.github/workflows/` because the access token used to publish this repository could not create workflow files; copy them to `.github/workflows/` (GitHub web UI: Add file > Create new file) to switch them on.

## Without the action

```bash
pip install ./backend                      # or: pip install "dq4ml @ git+https://github.com/Tejdeep-67/DQ4ML-Core#subdirectory=backend"
dq4ml check data.csv -t label --fail-under 80 --github      # annotations + $GITHUB_STEP_SUMMARY; exit status 1 on failure
dq4ml compare main/report.json pr/report.json --max-drop 2  # fail a PR that lowers the score by more than 2 points
```

The same commands work in any CI system; only `--github` is GitHub specific.
