# Agnes 3.1 Pro Gufo Extension

Out-of-tree source extension for Agnes 3.1 Pro on gufo.

**Status:** provider/probe/manifest skeleton. The extension claims an Agnes
3.1 Pro `qwen4exp` GGUF and registers its metadata and GPU-free probe. It does
not serve inference yet: the shared core changes and public runner API listed
in [docs/QUALITY.md](docs/QUALITY.md) are still pending.

Maintainer: `philtheriver` (repository owner).

## Scope and core-vs-extension split

Agnes 3.1 Pro is a 56-layer, 2560-wide, 512-expert `qwen4exp` model. The
reference gufo patch splits into two parts:

- **Gufo core / shared qwen4exp family (separate core PR):** add the
  56-layer `kAgnes3_1ProGeometry`, raise Gated DeltaNet rollback/chain capacity
  to 42 linear layers, accept `IQ4_NL` routed experts and upload them as Q8_0,
  and keep the Flash-Next probe from claiming a 56-layer trunk.
- **This extension (model-specific):** extension identity, provider ID,
  artifact keys, weight manifest and lock, GPU-free probe, sampling defaults
  placeholder, tests, documentation and future Agnes traits/kernels/runner.

This repository does not modify gufo core. Out-of-tree extensions may include
only `<gufo/ext/...>` public headers and link only the public extension targets
(`gufo_ext_runtime`, `gufo_ext_core`, `gufo_ext_cache`, `gufo_ext_hip` and the
experimental `gufo::qwen_family`). The qwen4exp model and engine libraries are
private today, so the runner factory stays fail-closed until a public
qwen4exp extension surface exists.

## Layout

```text
agnes-extension-repo/
├── extension.json          # Metadata manifest: provider, model, targets, key
├── models.lock.json        # Pinned HF files: path, size, SHA-256
├── extension.cmake         # Host library, HIP provider target, probe test
├── src/
│   ├── extension.cpp       # Extension registration entrypoint
│   ├── probe.cpp/.hpp      # GPU-free qwen4exp architecture/format probe
│   └── provider.cpp        # Provider metadata and probe registration
├── tests/
│   └── probe_test.cpp      # Synthetic GGUF probe tests (+ optional real file)
├── docs/
│   ├── QUALITY.md          # Verified scope, blockers and evidence
│   ├── BENCHMARKS.md       # Benchmark table markers (not yet measured)
│   └── artifacts/bench.json
├── .github/workflows/check.yml
├── flake.nix / flake.lock  # Pinned gufo package with this extension
├── LICENSE
└── README.md
```

## What the probe checks

`ProbeAgnesGguf` reads only GGUF metadata and tensor headers, with no GPU:

- `general.architecture` must be `qwen4exp`;
- `qwen4exp.embedding_length` must be 2560;
- the trunk (`qwen4exp.block_count` minus `qwen4exp.nextn_predict_layers`) must
  be 56 layers;
- canonical trunk routed-expert tensors
  (`blk.<layer>.ffn_{gate,up,down}_exps.weight`) must use Q4_K, Q5_K, Q6_K,
  Q5_1, Q8_0 or IQ4_NL.

Appended MTP layers, noncanonical layer spellings, unrelated tensors and other
expert formats do not decide the owner. The real zephel01 Q4_K_M artifact has
Q4_K gate/up experts and IQ4_NL down experts on all 56 trunk layers.

## Weights

The manifest pins `zephel01/Agnes-3.1-Pro-GGUF` at
`fa88bfe0d78b16ef74ac63f8cfce8792f32626ed`:

| Role | Files | Install |
| --- | --- | --- |
| `weights` | `Agnes-3.1-Pro-Q4_K_M-00001..00003-of-00003.gguf` | required |
| `mmproj` | `mmproj-Agnes-3.1-Pro-BF16.gguf` | optional |

The weights use the `qwen-community-1.0` license. `models.lock.json` records
their sizes and SHA-256 digests for `gufo model install`.

## Build and test

Once a gufo revision with the core PR and public qwen4exp surface is pinned:

```sh
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=/absolute/path/to/agnes-extension-repo
cmake --build --preset gpu-test --target gufo agnes_3_1_pro_probe_test --parallel 4
ctest --preset gpu-full -R '^agnes_3_1_pro\.' --output-on-failure
build/gpu-test/gufo diagnose --section extensions --json
```

The probe test can also be run against a real GGUF:

```sh
AGNES_3_1_PRO_MODEL=/path/to/Agnes-3.1-Pro-Q4_K_M-00001-of-00003.gguf \
  ./build/gpu-test/agnes_3_1_pro_probe_test
```

Offline checks that currently pass are listed in
[docs/QUALITY.md](docs/QUALITY.md#offline-checks). The flake pin must be updated
to the gufo revision that carries the core changes before a Nix build of the
serving extension is meaningful.

## Known blockers

- Gufo core support for the 56-layer geometry, 42 GDN linear layers and
  `IQ4_NL` routed experts is not in this repository.
- No public out-of-tree qwen4exp runner/ModelTraits/operator-table API exists.
- No HIP/GPU load or inference has been validated.
- The custom chat template, sampling defaults, drafter, vision, TP=2 and
  benchmarks remain pending.

See [docs/QUALITY.md](docs/QUALITY.md) for details and the reference patch
paths.

## Release history

- `0.1.0` — Initial out-of-tree skeleton: manifest, locked weights, GPU-free
  probe, fail-closed provider registration and synthetic probe tests.
