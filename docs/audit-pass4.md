# Fourth-pass performance and concurrency validation

Compared with `99edd56` on Windows using an i5-13600K with 20 logical
processors and an RTX 3060 with 12 GiB. The development-profile probes used
optimized model and compute crates, a repeated 44,960-sample speech window,
and recycled audio buffers. The test voice had 19,949 768-dimensional
vectors in 511 lists, one probe and a longest list of 354 vectors.

## Live inference

| Probe | Before | After |
| --- | ---: | ---: |
| Worst active DirectML call while a second pipeline loads, device reuse on | 841 ms | 65 ms |
| Median GPU dispatch, indexed voice at zero blend | 44.9–45.1 ms | 32.1–37.4 ms |
| Median GPU dispatch, indexed voice at half blend | 44.8–45.1 ms | 36.4–39.9 ms |
| DirectML execution scratch budget, indexed graphs combined | 140.9 MiB | 111.0 MiB |
| Raw FAISS tensor in the Synth package | 60.1 MiB | 0 MiB |
| Two CPU streams, six threads each, per-stream median service | 605–628 ms | 310–316 ms |

Four overlapping DirectML loads had peak active calls of 46.4, 43.6, 58.5
and 64.8 ms. The active pipeline and loading pipeline shared the adapter.
Each had its own command queue and fence. The retrieval runs alternated
indexed and unindexed loads, skipped three warmup calls and measured eleven
calls per control setting. In the final run the unindexed medians were
36.8 and 37.1 ms, compared with 37.0 and 37.3 ms for indexed zero blend.

The encoder and synthesis graphs exchange features through reusable host
buffers for indexed voices. Search stays compiled so crossing zero requires
no model reload. Its vector bank remains resident. The summed persistent
graph budget grew from 1,344.7 to 1,346.0 MiB as the search changed from
dense to tiled sparse on this voice. Resource budgets describe graph
allocations and exclude additional driver memory. The Synth loader now
opens a separate index reader when needed. CPU memory reports include
decoded arrays and search scratch under `retrieval`.

The comparison replayed six blocks in order with (blend, protection) pairs
(0, 0.33), (0.5, 0.33), (0, 0), (0.5, 0.5), (1, 0) and (0, 0.5).
Each produced 12,400 samples. All three zero-blend blocks matched the
previous graph byte for byte. With retrieval active, switching the search
algorithm changed floating-point rounding. The maximum absolute sample
difference was 0.002643, the largest block RMSE was 0.000320 and the
lowest cosine similarity was 0.99999768. The smaller GPU regression also
compares partial query tiles to dense search with multiple probes.

## CPU scheduling

Each pipeline shares one worker pool among its own stages. Separate pipelines
can dispatch concurrently even when their settings match. The six-thread
comparison used rolling pitch, 0.5 blend, OS scheduling, no spin and twelve
250 ms arrivals per stream. Both the old and the new six-thread runs missed
all scheduled deadlines on this host. Removing serialization reduced queue
growth but could not make one six-thread inference fit in 250 ms.

Automatic selection now retains the prior count through 12 available logical
processors. Larger hosts use the available count minus six, capped at 12.
An explicit count still takes precedence. Each simultaneous pipeline can use
the full configured count, so contention remains possible.

| Final automatic run, 12 threads per pipeline | Median service | Missed deadlines |
| --- | ---: | ---: |
| Single stream | 202.8 ms | 0/12 |
| Two streams, 125 ms apart | 222.2 and 214.1 ms | 2/24 |
| Two streams, simultaneous | 224.2 and 221.0 ms | 0/24 |

Two earlier 12-thread runs missed 0/48 staggered deadlines and 9/48
simultaneous deadlines. The probes retained every queued job, measured
completion relative to scheduled arrival, and excluded device callbacks and
OBS scheduling. Host load affects the results. These measurements do not
guarantee uninterrupted audio.

## Coordination and shutdown

- FFI command generation, pending commands and live edits are ordered under
  the mailbox lock. Worker startup acknowledges activation and returns the
  engine on cancellation or setup failure.
- Dependency cancellation cannot overwrite a terminal state. The desktop
  assigns sequence numbers in delivery order and drains each window outside
  the registry lock.
- TensorRT publication protects each live rollback directory with its profile
  lock. Interrupted publication can be recovered on the next acquisition.
- Cache waiters poll cancellation every 20 ms. Desktop quit signals before
  waiting for the command lock. OBS stop, reconfiguration and destruction
  also cancel obsolete work. A native build already executing runs to its
  next safe boundary. In a cold run, cancellation was requested at 0.96 s
  during HuBERT and returned at 3.41 s. Only the reusable HuBERT plan was
  sealed. No later plan started and no pipeline manifest was published.

## Verification

Use the repository SDK environment and a DirectML-capable adapter for the
hardware tests. The model-specific measurements used local files outside
Git. The concurrency tests and the small indexed GPU regression use mock
hosts or repository fixtures. No live microphone, running OBS instance or
interactive desktop session was used.

```powershell
rtk cargo fmt --all -- --check
rtk cargo check --workspace --all-features
rtk cargo test --workspace
rtk cargo test --workspace --all-features
rtk cargo test -p vocal-directml --features native --lib -- --include-ignored --test-threads=1
rtk cargo test --manifest-path apps/tauri/src-tauri/Cargo.toml --all-features --lib
npm --prefix apps/tauri test
npm --prefix apps/tauri run build
```
