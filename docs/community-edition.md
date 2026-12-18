# Submitting MojoDEC to modular-community

Wait until both of these are available:

- **NuMojo for Mojo 1.3.** MojoDEC's API uses NuMojo arrays, and the
  published `numojo` 0.12.0 requires `mojo-compiler >=1.2.0,<1.3.0`.
- **molina on modular-community**, built with Mojo 1.3.0 (see molina's
  `docs/community-edition.md`).

The modular-community CI builds only against the stable channel
(`https://conda.modular.com/max`), never `max-nightly`. A recipe that
fails CI is deleted automatically after four weeks.

To check:

```sh
pixi search -c https://prefix.dev/modular-community -c https://conda.modular.com/max numojo
pixi search -c https://prefix.dev/modular-community -c https://conda.modular.com/max molina
```

Status as of 2026-12-17: Mojo 1.3.0 and MAX 26.8.0 are on the stable
channel (released that day), and `pixi.toml` and the recipe pin them. The
tests and examples pass on them, and the recipe builds and passes its test
with the CI's channels, the vendored NuMojo (`numojo: vendored`), and a
molina package built locally from molina's own recipe. The newest
`numojo` is still 0.12.0 (Mojo 1.2); NuMojo's main branch supports a Mojo
1.3 nightly (2026-12-13) but has no release for 1.3 yet. molina is not on
modular-community yet: it goes first.

## Checklist

### 1. Move MojoDEC off the vendored NuMojo

- [ ] In `pixi.toml`, add `numojo` at the new release under
      `[dependencies]`, and add `https://repo.prefix.dev/modular-community`
      to `channels`.
- [ ] Delete `third_party/` and the `numojo` task. Drop `depends-on =
      ["numojo"]` and `-I build` from the other tasks and from
      `tests/run_all.sh`, `examples/run.sh` and `docs/*.py`.
- [ ] Fix anything the new NuMojo release changed relative to the patched
      0.12.0.
- [ ] Update the README installation notes, the Toolchain section of
      `AGENTS.md`, and `docs/publishing.md`.
- [ ] In `conda.recipe/recipe.yaml`, set `numojo: package` and
      `numojo_version`, then remove the `vendored` branches.

### 2. Update for Mojo 1.3.0

- [x] In `pixi.toml`, move the pins from the release candidate to the
      releases: `mojo = "==1.3.0"`, `max-core = "==26.8.0"` (check the
      MAX version that pairs with Mojo 1.3.0), and the `mojo-compiler`
      build variant `["1.3.0"]`; and move `channels` to
      `https://conda.modular.com/max`. Keep the exact pins: with
      `max-nightly` in `channels`, a range would pick up 1.4 nightlies.
      Bump molina's `rev` to the commit released for 1.3.0.
- [x] Run `pixi install`, `pixi run test`, and `pixi run examples`, and fix
      anything 1.3.0 broke (nothing did). The property tests need a proptest checkout
      (or the proptest package, once it's published).
- [x] In `conda.recipe/recipe.yaml`, set `mojo_version: "1.3.0"` and the
      matching `max_version`. Bump `version` too if you're releasing more
      than 0.1.0, and keep it in step with `version` in `pixi.toml`.
- [ ] Build and test the package locally against the stable channel
      (done already with the vendored NuMojo and `-c ../molina/output`;
      redo it with `numojo: package` once step 1 is done):
      ```sh
      rattler-build build --recipe conda.recipe/recipe.yaml \
        -c conda-forge -c https://conda.modular.com/max \
        -c https://prefix.dev/modular-community
      ```
      The test should print `mojodec package OK` and `all tests passed!`.
- [ ] Commit and push. Note the full 40-character hash: `git rev-parse HEAD`.
- [ ] Optional: tag it, `git tag v0.1.0 && git push --tags`.

### 3. Wait for molina

- [ ] molina's recipe must be merged into modular-community, built with
      Mojo 1.3.0, before MojoDEC's PR (see molina's
      `docs/community-edition.md`). Check:
      `pixi search -c https://prefix.dev/modular-community molina`.
- [ ] Set `molina_version` in `conda.recipe/recipe.yaml` to that release,
      and build the package against the channels above, without
      `-c ../molina/output`.

### 4. Add the recipe to your modular-community fork

- [ ] Sync the fork with upstream and create a branch, e.g. `add-mojodec`.
- [ ] Create `recipes/mojodec/` with copies of
      `conda.recipe/recipe.yaml` and `conda.recipe/test_package.mojo`.
- [ ] In `recipes/mojodec/recipe.yaml`:
  - [ ] Replace the `source` entry (`path: ..`) with the pushed commit:
        ```yaml
        source:
          - git: https://github.com/bpr/MojoDEC.git
            rev: <full 40-character commit hash>
        ```
  - [ ] Delete the header comment, which refers to files in the MojoDEC repo.
- [ ] Build it with the channels the CI uses:
      ```sh
      rattler-build build --recipe recipes/mojodec/recipe.yaml \
        -c conda-forge -c https://conda.modular.com/max \
        -c https://prefix.dev/modular-community
      ```

### 5. Open the pull request

- [ ] Commit `recipes/mojodec/` and open a PR against
      `modular/modular-community`.
- [ ] Watch the CI. It also builds on linux-aarch64 and osx-arm64, which
      have only been tested here on linux-64. Check that `matplotlib-base`
      and `numpy` resolve there too.
- [ ] CodeQL: the package is all Mojo (`mojodec.vis` calls matplotlib
      through Python interop but ships no Python files), so it shouldn't
      be needed. If reviewers count the `docs/*.py` build scripts, set up
      CodeQL for the repository.

### 6. After it's merged

- [ ] In `README.md`, replace the installation notes that build from a
      clone with install instructions: add
      `https://repo.prefix.dev/modular-community` to `channels` in
      `pixi.toml`, then `pixi add mojodec`.

## Later releases

- New MojoDEC version: bump `version` (recipe and `pixi.toml`), set
  `build.number: 0`, push, then update `rev` (and `version`) in
  `recipes/mojodec/recipe.yaml` and open a new PR.
- New Mojo release, same MojoDEC: once molina (and NuMojo) are rebuilt
  for it, change `mojo_version` and `max_version` (and `molina_version`
  or `numojo_version` if they needed a new version), increment
  `build.number`, and open a PR. The compiler and MAX are pinned exactly
  because a `.mojoc` only loads in the compiler that built it.

See `docs/publishing.md` for how the recipe works.
