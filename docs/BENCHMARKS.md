# Agnes 3.1 Pro benchmarks

No hardware measurement exists yet. Measuring requires a gufo build with the
56-layer qwen4exp geometry, IQ4_NL routed-expert loading and the public runner
API described in [QUALITY.md](QUALITY.md).

Measure from a gufo checkout on the target host, then fill the tables from
`benchmarks.json`. Keep the host, the weights, the gufo revision and the
extension commit in the notes outside the markers.
[Benchmark configuration](artifacts/bench.json) · [Quality](QUALITY.md)

## Single-user autoregressive

<!-- bench:single-ar -->
<!-- /bench -->

## Multiple-user autoregressive

<!-- bench:multi-ar -->
<!-- /bench -->

## Loading and memory

<!-- bench:loading -->
<!-- /bench -->

<!-- bench:memory -->
<!-- /bench -->
