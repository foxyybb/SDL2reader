# Contributing

SLD2reader is a **BYO-files** tool for inspecting and exporting data from
`SLD2` dictionary files. Public contributions should stay on the safe side of
that boundary: improve code, docs, validation, and reverse-engineering notes
without committing licensed source inputs or derived dictionary exports.

## Ground rules

- Do **not** commit `.sdc` files.
- Do **not** commit converted dictionary outputs unless you are certain you can
  redistribute them.
- Keep public claims conservative:
  - decoded export coverage varies by file family
  - some export paths remain experimental
  - higher-fidelity structured output is useful, but not yet a byte-faithful
    recreation of every original presentation detail

## Local workflow

1. Use Python 3.10+.
2. Keep personal inputs and generated outputs in ignored paths such as `out_*/`.
3. Sanity-check the CLI:

   ```bash
   python3 sld2reader.py --help
   ```

4. Run the lightweight code check:

   ```bash
   python3 -m compileall sld2reader.py sld2reader_lib
   ```

5. If you are working on specialized local fixtures, run the relevant local
   export/validation commands for those files before publishing changes.

## Publishing checklist

- Review `git status` before committing; only code, docs, and publish-safe
  metadata should be tracked.
- Keep `.gitignore` and `.gitattributes` aligned with output artifacts and any
  optional local reference material.
- Add an explicit top-level license for your own code before publishing
  publicly.
- Update `README.md` and `WORKFLOW.txt` whenever commands, outputs, or repo
  layout change.
