# Submitting MojoDEC to modular-community

Wait until **molina is on modular-community**, built with Mojo 1.3.0
(see molina's `docs/community-edition.md`). MojoDEC depends on nothing
else outside Mojo's standard library (and Python, NumPy, and matplotlib
for plotting).

The modular-community CI builds only against the stable channel
(`https://conda.modular.com/max`), never `max-nightly`. A recipe that
fails CI is deleted automatically after four weeks.

To check:

```sh
pixi search -c https://prefix.dev/modular-community -c https://conda.modular.com/max molina
```

Status as of 2026-12-18: Mojo 1.3.0 is on the stable channel (released
2026-12-17), and `pixi.toml` and the recipe pin it. MojoDEC no longer
uses NuMojo (its integer arrays are its own `IArray`) or MAX. The tests
and examples pass. molina is not on modular-community yet: it goes
first.

## Checklist

### 1. Move MojoDEC off NuMojo

- [x] Replace NuMojo's `NDArray` with MojoDEC's own `IArray[dtype]`
      (`mojodec/core/iarray.mojo`; `IntArray` is `IArray[DType.int]`),
      delete `third_party/` and the `numojo` task, and drop `max-core`
      from the package (it stays in the `bench` environment for
      `benchmarks/parallel_for.mojo`).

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
- [x] In `conda.recipe/recipe.yaml`, set `mojo_version: "1.3.0"`. Bump `version` too if you're releasing more
      than 0.1.0, and keep it in step with `version` in `pixi.toml`.
- [ ] Build and test the package locally against the stable channel
      (done with the vendored NuMojo and `-c ../molina/output`; redo it
      without NuMojo):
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
- New Mojo release, same MojoDEC: once molina is rebuilt for it, change
  `mojo_version` (and `molina_version` if it needed a new version),
  increment `build.number`, and open a PR. The compiler is pinned exactly
  because a `.mojoc` only loads in the compiler that built it.

See `docs/publishing.md` for how the recipe works.
