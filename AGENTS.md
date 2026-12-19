# Working on little_learner

Put reusable Rust code in `little_learner` and executable examples in `little_learner_app`. CI tests both debug and release builds.

Run these checks from the repository root.

```sh
nix develop -c cargo test
nix develop -c cargo clippy
nix develop -c cargo test --release
```
