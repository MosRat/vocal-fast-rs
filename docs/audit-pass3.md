# Third-pass audio and inference validation

These results cover the changes following `3496a07` on Windows with a GeForce
RTX 3060. The measurements describe one machine and the local model fixtures.
They do not establish latency or memory limits for other models.

## Live audio

Capture and render slots carry the capture generation. A gap invalidates
queued samples, partially drained blocks and any late result from a running
batch. Regression tests cover capture overflow, playback below prefill,
blocked publication and interruption during inference. The counting allocator
observed zero allocations across eight warmed 160-frame passthrough batches.
This measurement covers the worker adapter and passthrough engine only.

The OBS filter reads the active port's latency from each successful converted
callback. Core ABI 1.1 places `latency_100us` at offset 14 in the existing
16-byte process report. Deploy the filter and core together. A 1.0 core
returns zero in those bytes. The DLL integration test covered asynchronous
configuration and report layout. Live OBS and physical device timing were
outside this run.

## Measurements

| Probe | Reference | Updated |
| --- | ---: | ---: |
| CPU IVF search per block, six threads available | 25.35 ms serial | 1.41 ms batched |
| LCG excitation per block, release build | 1.78 ms | 0.31 ms |
| Xorshift excitation per block, release build | 1.87 ms | 0.47 ms |
| CPU peak working set | 1,778 MiB | 1,087 MiB |
| CPU peak commit | 1,909 MiB | 1,378 MiB |
| DirectML peak working set | 1,387 MiB | 968 MiB |
| DirectML peak commit | 2,867 MiB | 2,866 MiB |

The synthetic IVF fixture has 140 queries, 768 dimensions, 2,048 lists,
one vector per list and one probe. Results matched direct L2 exactly over
15 iterations. Dense lists or additional probes change the balance between
centroid search and reranking. Excitation timings sum the means for a
192 × 281 latent tensor and 112,400 decoder samples over 50 iterations.
The retained values and final random generator state matched full generation.

Memory figures use the Windows process peak working set and peak pagefile
usage counters sampled every 10 ms in separate dev-profile processes. Each
run includes loading and inference on a 44,960-sample window. CPU used the
`benchmark` example with six threads and two measured iterations. DirectML
used `validate pipeline` with mixed precision, one measured iteration,
full-window pitch and diagnostics off. The DirectML process committed about
the same amount of memory while keeping fewer pages resident. These numbers
do not measure GPU VRAM.

## Output comparisons

- CPU produced 12,400 samples. The last comparison against the original build
  had maximum absolute error 0.000023 and RMS error 0.0000031. The packed
  real FFT changes floating-point reduction order.
- DirectML full-window audio matched exactly. Rolling pitch with diagnostics
  off previously failed graph compilation with `0x80070057`. Gathering the
  median from TopK fixed compilation. The resulting audio matched the original
  diagnostic run exactly, as did all 33 tensors with diagnostics enabled.
- The 64 MiB DirectML sparse bank limit selected dense search on the indexed
  fixture. Compared with the previous automatic selection at index ratio 0.5,
  maximum absolute audio error was 0.001105 and RMS error was 0.000215.
  The previous build forced to dense search produced identical samples.
- TensorRT shared activation storage preserved three recorded chunks and
  their diagnostic tensors byte for byte. Compact uploads matched full
  uploads across four retrieval and protection settings, including native
  graph replay with parallel acoustic stages. HuBERT gets a separate buffer
  when it can overlap RMVPE.

## Reproduction

Use the native SDK environment described in the backend build instructions.
The timing probes generate their own data. The DirectML test also checks a
complete voice graph when `VOCAL_TEST_DML_ROLLING_SOURCES` points to a rolling
source manifest. The TensorRT comparison needs a tail-mode pipeline manifest,
an indexed voice and a matching float32 input window in
`VOCAL_TEST_TRT_ARTIFACTS`, `VOCAL_TEST_TRT_VOICE` and `VOCAL_TEST_TRT_WAVE`.

```powershell
rtk cargo test -p vocal-session --test zero_alloc
rtk cargo test -p vocal-cpu --features native --lib benchmark_ivf -- --ignored --nocapture
rtk cargo test -p vocal-types --release benchmark_excitation -- --ignored --nocapture
rtk cargo test -p vocal-directml --features native --lib -- --include-ignored --test-threads=1
rtk cargo test -p vocal-tensorrt --features native --lib compact_upload -- --ignored --nocapture
```
