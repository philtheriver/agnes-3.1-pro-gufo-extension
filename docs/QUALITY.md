# Agnes 3.1 Pro quality

This extension is a provider/probe/manifest skeleton. It claims an Agnes 3.1
Pro `qwen4exp` GGUF and registers the provider metadata, but it does not yet
serve inference. No numerical, GPU or HTTP conformance result exists yet.

## Current status

Implemented in this repository:

- `extension.json` declares extension `agnes_3_1_pro`, provider
  `agnes-3-1-pro-q4`, artifact key `gguf:qwen4exp`, model ID
  `agnes-3-1-pro-q4` and the `zephel01/Agnes-3.1-Pro-GGUF` Q4_K_M weights plus
  optional `mmproj` component. `models.lock.json` pins the file sizes and
  SHA-256 digests.
- `src/probe.cpp` implements the GPU-free GGUF probe with public
  `<gufo/ext/gguf_reader.hpp>` and `<gufo/ext/text.hpp>` headers. It claims only
  `general.architecture = qwen4exp`, `qwen4exp.embedding_length = 2560` and a
  56-layer trunk (`block_count - nextn_predict_layers`). It accepts trunk routed
  experts in Q4_K, Q5_K, Q6_K, Q5_1, Q8_0 and IQ4_NL, and ignores appended MTP
  layers and noncanonical or unrelated tensor names.
- `src/provider.cpp` registers the provider metadata and text probe callbacks
  on HIP builds. Its runner factory is fail-closed and returns an explicit
  error naming the missing core support.
- `tests/probe_test.cpp` builds synthetic GGUF fixtures in memory and checks
  the format, tensor-name and metadata boundaries; it also checks a real file
  path when `AGNES_3_1_PRO_MODEL` is set.
- Sampling defaults currently return the shared Qwen3.8 preset through the
  public `sampling::PresetDefaults` helper. The model card has not pinned its
  own preset yet.

## Offline checks

The following checks ran on this tree without a GPU build:

- JSON schema validation of `extension.json` against
  `gufo/schemas/extension.schema.json` (Draft 2020-12): pass.
- gufo's pure-CMake manifest validation (`gufo_extension` +
  `gufo_extensions_validate`): pass.
- `tools/models/lock.py --check` against `extension.json` and
  `models.lock.json`: pass.
- Probe test compiled with C++20 against the public headers and the reference
  gufo host sources, then run with synthetic fixtures: pass.
- Probe test run with `AGNES_3_1_PRO_MODEL` pointing at the real
  `Agnes-3.1-Pro-Q4_K_M-00001-of-00003.gguf` shard: pass.

## Remaining blockers

1. **Core geometry and loading support.**
   The reference gufo patch adds `kAgnes3_1ProGeometry` (56 layers, 2560 wide,
   512 experts), raises the Gated DeltaNet rollback/chain capacity to the 42
   linear layers of a 56-layer trunk, accepts `IQ4_NL` routed experts and
   re-encodes them to Q8_0 at upload, and restricts the Flash-Next probe to a
   48-layer trunk. Those are shared qwen4exp/core changes and belong in a
   separate gufo core pull request, not in this extension repository.
2. **No public out-of-tree qwen4exp runner surface.**
   An out-of-tree extension may include only `<gufo/ext/...>` headers and link
   only the public extension targets (`gufo_ext_runtime`, `gufo_ext_core`,
   `gufo_ext_cache`, `gufo_ext_hip`, `gufo::qwen_family`). The qwen4exp
   `ModelTraits`, `DefaultOps<Geometry>` and engine targets are private today;
   `gufo::qwen_family` does not export the qwen4exp model or engine
   implementation. A public experimental qwen4exp family API (or an explicit
   exported dependency contract) must land in gufo before `src/traits.*`,
   `src/kernels/` and the real runner factory can compile out of tree.
3. **No GPU validation.**
   A HIP build and real load/inference were not attempted. Verify the 56-layer
   kernel instantiations, the 42-entry GDN layer batch, and IQ4_NL to Q8_0
   expert upload on a Strix Halo host.
4. **Quant-format memory cost.**
   The Q4_K_M file is about 114.66 GB across three shards. The 56 routed down
   experts are IQ4_NL (24.61 GiB); the exact Q8_0 re-encode adds about 21.9 GiB
   of device weights. Native IQ4_NL routed kernels are needed to avoid that
   cost. The file's native context is 1,000,000 tokens; serving it on a 128 GB
   host needs a small explicit `--context`.
5. **Chat template and sampling.**
   The GGUF stores a custom 9,996-character chat template with a forced system
   prompt, distinct from the compiled Qwen3.8 renderer. A pinned template
   profile and renderer/test coverage are required before claiming chat
   parity. The sampling defaults are placeholder Qwen3.8 values.
6. **No drafter, vision, TP=2 or benchmarks.**
   No MTP/DFlash2 sidecar ships for this artifact, and the extension advertises
   no speculative backend. The `mmproj` is declared as optional model data but
   vision is not wired. TP=2 still refuses Agnes, and no performance or quality
   measurement exists yet.
