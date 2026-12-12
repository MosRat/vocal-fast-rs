# Native SDK review, December 2026

## Versions and compatibility

[The native SDK manifest](../scripts/native-sdks.json) holds the source revision,
download URL and checksums used by the Windows setup scripts and CI.

| Component | Previous | Selected | Compatibility |
| --- | --- | --- | --- |
| [oneDNN](https://github.com/uxlfoundation/oneDNN/releases/tag/v3.14.2) | 3.10.2 | v3.14.2 | Both synchronous thread pools implement the new `wait()` method. Each `parallel_for` joins its workers before returning. |
| [TensorRT for RTX](https://developer.nvidia.com/tensorrt-rtx) | 1.6.1.120 | 1.7.1.116 | Windows x64 with CUDA 13.4. NVIDIA labels 1.8 early access. Cargo can still build against 1.6 for comparison. |
| [DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4) | 1.15.4 | 1.15.4 | The latest stable NuGet package and the current DirectMLX header already matched the project. |
| [WASAPI](https://docs.rs/wasapi/0.28.0/wasapi/struct.Handle.html) | 0.25.0 | 0.28.0 | The fallback backend now uses the exposed event handle to wait for audio or shutdown. |

The oneDNN v3.14.2 tag still sets [`PROJECT_VERSION` to 3.14.1](https://github.com/uxlfoundation/oneDNN/blob/v3.14.2/CMakeLists.txt#L61).
The setup script checks both Git HEAD and the installed `dnnl_version_hash.h`
against `4db284662a37cf46401655b5ee99391d9de52c00`. The runtime version
string alone cannot distinguish these builds.

## Warm inference on one Windows x64 machine

| Pipeline | Previous p50 / p95, ms | Selected p50 / p95, ms | Median change |
| --- | ---: | ---: | ---: |
| CPU, 12 workers | 159.30 / 172.00 | 137.68 / 141.94 | 13.6% faster |
| TensorRT, default scheduling | 11.55 / 13.02 | 12.39 / 13.91 | 7.3% slower |
| TensorRT, parallel acoustic stages | 10.16 / 11.42 | 10.54 / 12.05 | 3.7% slower |

The CPU upgrade saved 21.62 ms per block. The oneDNN DLL shrank from
17.34 to 10.23 MiB. Those sizes describe the files on disk. The warmed
CPU and TensorRT loops recorded zero Rust heap allocations with recycled
output buffers. The counter does not measure native or GPU allocations.

On the RTX 3060 the 1.7 SDK added 0.84 ms to a median block with default
settings. Both builds replayed native CUDA subgraphs 25 times in 27 calls.
For a lower median on this card, `VOCAL_TRT_PARALLEL_ACOUSTIC=1` overlaps
HuBERT and pitch estimation at the cost of separate GPU working memory.
The default stays sequential. The parallel timing is indicative because
other builds were active during part of that run. Validate scheduling on
the target GPU before changing the default.

### Method and limits

- Intel Core i5-13600K, no affinity pinning or CPU spin wait, RTX 3060 12 GiB.
  Both SDK pairs used the same project source and optimized development
  profile. Each TensorRT version used its own serialized plans.
- Each call processed the same 44,960-sample mono speech window at 16 kHz,
  with a 250 ms step, RVC v2 voice, 19,949 × 768 retrieval index and a 0.5
  retrieval ratio. Timings exclude model preparation, callbacks and playback
  buffering. End-to-end microphone latency needs a separate measurement.
- Run order was previous, selected, selected, previous. Discard four warmups
  per run. Pool 13 CPU or 22 GPU measured blocks per run for each SDK.
  Exclude the additional output capture from timing.
- Compare 12,400 output samples per backend against the previous SDK.
  CPU RMSE was 0.00000127 with a maximum absolute difference of 0.000014.
  TensorRT RMSE was 0.000531 with a maximum difference of 0.00526 and
  cosine similarity of 0.999993. This single input cannot establish
  perceptual equivalence across voices.
- The DirectML SDK was unchanged. All 23 DirectML tests passed with hardware
  cases enabled. The Windows debug installer was extracted and all nine
  runtime files matched the size and SHA-256 in its build manifest. The
  packaged core produced audio through each backend with no DLL conflict.

## Maintenance findings

- Deployment used to read entire DirectML binaries for equality checks and
  could miss same-size TensorRT updates. The shared comparison uses two
  256 KiB buffers and stages changed files beside their destination before
  renaming. An unchanged DLL keeps its timestamp.
- The linked SDK header selects the TensorRT import libraries, deployment
  names, loaded-module checks and cache identity. The installer also checks
  the complete version against the manifest. Switching SDKs incurs a fresh
  plan build on first load.
- The WASAPI endpoints share an owned manual-reset event. This removes the
  fallback's 50 ms timeout and the native path's integer handle transfer.
  A hardware-independent test checks that both waiters see shutdown and
  that shutdown wins when audio is ready at the same time.
- The OBS test uses the external runtime directory containing the built
  core and its dependencies. A native build now exercises the same DLL
  search arrangement as a packaged install.
