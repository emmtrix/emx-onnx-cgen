# Plans

Plans for larger changes that are worked on later. One Markdown file per plan.

Each plan states:

- **Status**: `idea` (a collection of ideas, nothing decided), `analysis`,
  `planned` or `in progress` (with branch/PR).
- **Problem**: what is missing and why it matters.
- For a design decision, the parts that `AGENTS.md` asks of a design note:
  options (alternatives considered), decision, consequences.
- **Steps**: the PRs still to do, each usable on its own, so that `main`
  stays green.
- **Open questions**: decisions that are still open.
- **References**: related PRs, branches, docs.

Update the status when work starts. A plan lists only the work still to do:
a finished step is deleted, not marked as done, and the open steps are
renumbered. When the plan is done or dropped, delete it.

The history stays in git and in the PRs. What stays valid after the work is
done (the design, how a feature is used) moves to a note in `docs/` (such as
`docs/state-aliasing.md`), to `README.md` or to code comments in the PR that
implements it, not into the plan.
