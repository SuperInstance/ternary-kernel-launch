# Changelog

## 0.2.0

- Sizes that need more than `u32::MAX` blocks are an error. Before, the grid was cut to fit.
- The `compute_*` functions and `build_config` return `Result`; a block size of 0 is refused. `LaunchParams2d::total_threads` returns `u128`.
- Large payloads and element counts no longer overflow.
- `StreamQueue::completed_counter` feeds an `EventPool` from the stream; `duration_of` reads the simulated time.
- `step` with zero throughput does nothing. Waiting on an unknown event returns at once.
- Licence is MIT, matching the LICENSE file.

## 0.1.0

First release.
