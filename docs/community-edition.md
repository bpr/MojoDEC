# Submitting MojoDEC to modular-community

MojoDEC depends on molina, which is on modular-community (0.1.0, built with
Mojo 1.3.0, since 2026-12-22), and on nothing else outside Mojo's standard
library (and Python, NumPy, and matplotlib for plotting).

The modular-community CI builds only against the stable channel
(`https://conda.modular.com/max`), never `max-nightly`. A recipe that
fails CI is deleted automatically after four weeks.

Status as of 2026-12-27: ready to submit. The branch `add-mojodec` of the
fork has the recipe, which builds and passes its test with the CI's
channels. It isn't pushed yet, and no pull request is open.

## Checklist

### 1. Update for Mojo 1.3.0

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
- [x] In `conda.recipe/recipe.yaml`, set `mojo_version: "1.3.0"`. Bump `version` too if you're releasing more
      than 0.1.0, and keep it in step with `version` in `pixi.toml`.
- [x] Build and test the package locally against the stable channel
      (the package depends only on `mojo-compiler`, `molina`, `python`,
      `numpy` and `matplotlib-base`):
      ```sh
      rattler-build build --recipe conda.recipe/recipe.yaml \
        -c conda-forge -c https://conda.modular.com/max \
        -c https://prefix.dev/modular-community
      ```
      The test should print `mojodec package OK` and `all tests passed!`.
- [x] Commit and push. Note the full 40-character hash: `git rev-parse HEAD`.
- [ ] Optional: tag it, `git tag v0.1.0 && git push --tags`.

### 2. Wait for molina

- [x] molina's recipe must be merged into modular-community, built with
      Mojo 1.3.0, before MojoDEC's PR (see molina's
      `docs/community-edition.md`). Check:
      `pixi search -c https://prefix.dev/modular-community molina`.
- [x] Set `molina_version` in `conda.recipe/recipe.yaml` to that release
      (0.1.0), and build the package against the channels above.

### 3. Add the recipe to your modular-community fork

- [x] Sync the fork with upstream and create a branch, e.g. `add-mojodec`.
- [x] Create `recipes/mojodec/` with copies of
      `conda.recipe/recipe.yaml` and `conda.recipe/test_package.mojo`.
- [x] In `recipes/mojodec/recipe.yaml`:
  - [x] Replace the `source` entry (`path: ..`) with the pushed commit:
        ```yaml
        source:
          - git: https://github.com/bpr/MojoDEC.git
            rev: <full 40-character commit hash>
        ```
  - [x] Delete the header comment, which refers to files in the MojoDEC repo.
- [x] Build it with the channels the CI uses:
      ```sh
      rattler-build build --recipe recipes/mojodec/recipe.yaml \
        -c conda-forge -c https://conda.modular.com/max \
        -c https://prefix.dev/modular-community
      ```

### 4. Open the pull request

- [ ] Commit `recipes/mojodec/` and open a PR against
      `modular/modular-community`.
- [ ] Watch the CI. The recipe skips linux-aarch64 and osx-arm64 (molina
      is x86-64 Linux only), so only linux-64 should build.
- [ ] CodeQL: the package is all Mojo (`mojodec.vis` calls matplotlib
      through Python interop but ships no Python files), so it shouldn't
      be needed. If reviewers count the `docs/*.py` build scripts, set up
      CodeQL for the repository.

### 5. After it's merged

- [ ] In `README.md`, replace the installation notes that build from a
      clone with install instructions: add
      `https://repo.prefix.dev/modular-community` to `channels` in
      `pixi.toml`, then `pixi add mojodec`.

## Later releases

- New MojoDEC version: bump `version` (recipe and `pixi.toml`), set
  `build.number: 0`, push, then update `rev` (and `version`) in
  `recipes/mojodec/recipe.yaml` and open a new PR.
- New Mojo release, same MojoDEC: once molina is rebuilt for it, change
  `mojo_version` (and `molina_version` if it needed a new version),
  increment `build.number`, and open a PR. The compiler is pinned exactly
  because a `.mojoc` only loads in the compiler that built it.

See `docs/publishing.md` for how the recipe works.
