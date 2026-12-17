# CLAUDE.md

> **Note:** Core project architecture and coding standards are defined in [AGENTS.md](./AGENTS.md).

@AGENTS.md

This file holds what is specific to Claude Code: how to work in this
repository. Commands and everything about the code itself are in
AGENTS.md.

## Workflow

- Load the `mojo-syntax` skill before writing or reviewing Mojo, together
  with this repository's `mojo-code-style` skill, and
  `mojo-docstring-style` for doc strings. Add `mojo-python-interop` for
  the matplotlib calls in `mojodec/vis/` and the example drivers. The
  Modular skills are installed from `~/src/mojo/repos/skills` by symlinks
  in `~/.claude/skills/`; `git pull` there to update them. The style
  skills live in `.claude/skills/` and say how to refresh their copies of
  the guides.
- Run single test files while iterating; run `pixi run test` before
  calling a change done.
- After touching `third_party/numojo`, run `pixi run numojo` and update
  `third_party/numojo-mojo-1.3.patch`.
- A new user-visible feature gets a page (or section) in `docs/guide/`:
  the mathematics, the API, examples, and pitfalls; `pixi run docs-site`
  must still build.
- After changing doc strings, run `pixi run doc-check`; if it improved,
  `pixi run doc-check --update` lowers the baseline.
- After changing geometry, solvers or I/O, run the examples and compare
  with README.md's Examples table.
- `--show` opens matplotlib windows: don't run it from inside Claude Code.
  Give the user the command to run in their own terminal.

## Where to look

| Question                                   | Where                                                |
| ------------------------------------------ | ---------------------------------------------------- |
| Commands, architecture, conventions, traps | AGENTS.md                                            |
| Current Mojo syntax and idioms             | `mojo-syntax` skill                                  |
| Code style                                 | `mojo-code-style` skill                              |
| Doc string style                           | `mojo-docstring-style` skill, `docs/writing-docs.md` |
| Architecture overview, memory, build times | `docs/architecture.md`                               |
| Future ideas, rejected designs             | `docs/plan.md`                                       |
| MojoDEC ↔ PyDEC file mapping, differences  | README.md                                            |
| Expected example results                   | README.md, Examples table                            |
| User guide: the math behind features       | `docs/guide/`                                        |
| Vendored NuMojo patch                      | `third_party/README.md`                              |
