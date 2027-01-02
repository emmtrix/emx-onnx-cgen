# Contributing

Thank you for your interest in emx-onnx-cgen. Bug reports, models that do not
compile and pull requests are welcome.

## Contributor License Agreement (required)

We can merge a pull request only after you have signed our
[Contributor License Agreement](CLA.md). This applies to every contribution,
including documentation and small fixes. You sign once.

What it means in short:

- You keep the copyright in your work.
- emmtrix Technologies GmbH may license your contribution under any terms. This
  includes commercial and closed-source licenses and white-label products that
  do not name you.
- emmtrix may change the license of future versions.
- Versions that were already published under Apache-2.0 stay available under
  Apache-2.0.

You can open the pull request first and sign while we review it. If your
employer has rights to your work, the employer must agree or sign too.

If you cannot sign, please open an issue instead. Describe the problem and how
to reproduce it in your own words, without code for the fix. We can then
implement the fix ourselves.

## Pull requests

- Keep a pull request small and focused on one change.
- Add a test that fails without your change.
- Name every part that you took from another project, with its source and
  license.
- Name the parts that were generated with an AI tool and that you did not
  write or rework yourself.
- Run `ruff check` and `ruff format`, and the tests that your change affects.

[docs/development.md](docs/development.md) describes the local setup and the
tests. [AGENTS.md](AGENTS.md) contains the coding conventions and the checklist
for new operators.

CI for a first pull request starts only after a maintainer has approved it.
