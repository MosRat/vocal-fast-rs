# GitHub release workflow

The repository publishes Windows installers from two workflows:

1. `release-dispatch.yml` is started with `workflow_dispatch`. It validates the
   synchronized version declarations, computes an exact version or a major/minor/patch
   bump, updates the lockfiles, commits the release version on `main`, and
   creates the matching annotated `vX.Y.Z` tag.
2. `release.yml` listens for `v*.*.*` tags. It builds `Cpu` and `DirectMl`
   installers on `windows-latest`, uploads the installer and build manifest,
   creates `SHA256SUMS.txt`, and publishes the GitHub Release. TensorRT-RTX is
   an optional package built on GitHub-hosted runners.

`release.yml` also accepts `workflow_dispatch` with `publish=false`, which runs
both Windows packaging jobs without publishing a release. This is the smoke
test path for changes to the packaging workflow.

The dispatch workflow explicitly starts `release.yml` after creating the tag.
This is required because GitHub does not start a new workflow from events
created with the default `GITHUB_TOKEN`.

TensorRT-RTX is downloaded in an Ubuntu container job and passed to a
GitHub-hosted Windows runner as a one-day artifact. Both jobs use
[the native SDK manifest](../scripts/native-sdks.json). The default Windows x64
package pairs TensorRT-RTX 1.7.1.116 with CUDA Toolkit 13.4.3.

`scripts/ci/setup-cuda-ci.ps1` checks the SHA-256 of NVIDIA's
[13.4.3 component manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.3.json)
and each Windows archive. It stages the compiler, CRT, NVVM, CCCL, CUDA
runtime, cuFFT and NVTX headers under the runner's temporary directory.
The script verifies the compiler version and exports `CUDA_PATH` for later
steps. The download totals about 260 MB and leaves the display driver alone.

Leave `tensorrt_url` and `tensorrt_sha256` blank to use the pinned download.
To use an authorized mirror, supply both inputs for the same SDK version.
An optional `NVIDIA_API_KEY` repository secret is sent as a bearer token when
configured. The downloader verifies the archive SHA-256 and checks both import
libraries, runtime DLLs, headers and notices. The Windows build checks all
four version components in `NvInferVersion.h` before packaging.

The build copies the TensorRT SDK's `doc/Acknowledgements.txt` and
`doc/README.txt` into `licenses/tensorrt-rtx/`. Hosted builds include the CUDA runtime,
cuFFT and CCCL license files from their archives under `licenses/cuda/`.
The accompanying `README` records the toolkit version, source and manifest hash. Local builds with
the full CUDA toolkit copy its `EULA.txt`, `LICENSE`, and `README` instead.
The installer also includes oneDNN and DirectML notices for the enabled
backends. Enable redistribution only when the applicable SDK licenses permit it.

## Validate without publishing

The dispatch workflow has a dry-run input. It calculates and validates the
next version without changing the branch or creating a tag:

```powershell
gh workflow run release-dispatch.yml --ref main `
  --field bump=patch `
  --field dry_run=true
gh run watch
```

To exercise the Windows packaging matrix without creating a tag or release:

```powershell
gh workflow run release.yml --ref main --field publish=false
gh run watch
```

To test the TensorRT-RTX installer without creating a tag or publishing,
enable it explicitly. The CPU and DirectML jobs also run.

```powershell
gh workflow run release.yml --ref main `
  --field publish=false `
  --field include_tensorrt=true
gh run watch
```

## Publish a release

Set `--field include_tensorrt=true` on `release-dispatch.yml` to publish all
three Windows variants. A direct tag push builds CPU and DirectML by default.

The default patch bump reads the synchronized version from the repository.
Use `--field version=X.Y.Z` to select an exact version. This example publishes
all three packages with a patch bump.

```powershell
gh workflow run release-dispatch.yml --ref main `
  --field bump=patch `
  --field include_tensorrt=true `
  --field dry_run=false
gh run watch
```

The workflow refuses to overwrite an existing tag. Once the dispatched
`release.yml` run finishes, the installer and checksum assets appear on the
Release page. You can also run the version helper locally.

```powershell
python scripts/ci/release-version.py read
python scripts/ci/release-version.py bump 0.1.0 patch
python scripts/ci/release-version.py verify --expected 0.1.0
```

JavaScript actions use verified Node 24 releases: `checkout@v7.0.1`,
`setup-node@v7.1.0`, `setup-python@v7.0.0`, `upload-artifact@v7.0.2`,
`download-artifact@v8.0.2`, and `action-gh-release@v3.0.3`. The Rust toolchain
action uses its upstream `stable` channel.

## Verified hosted release

Release [v0.1.6](https://github.com/MosRat/vocal-fast-rs/releases/tag/v0.1.6)
was built entirely on GitHub-hosted runners. All packaging and publishing
jobs in [run 38065657590](https://github.com/MosRat/vocal-fast-rs/actions/runs/38065657590)
completed successfully. The Ubuntu container downloaded and verified the
TensorRT-RTX 1.6.1.120 Windows SDK; the Windows runner installed signed CUDA
13.4 compiler/development components and built the native graphs.

| Installer | Enabled backends | Bytes |
| --- | --- | ---: |
| Cpu | CPU graph | 8,169,787 |
| DirectMl | DirectML, CPU graph | 17,106,060 |
| TensorRt | TensorRT-RTX, DirectML, CPU graph | 204,138,940 |

All six downloaded installer/manifest assets matched `SHA256SUMS.txt`.
Each installer was extracted and its runtime DLLs and license files checked
against the build manifest. PE imports and delay imports had no unresolved
dependencies beyond Windows system libraries. The TensorRT installer also
passed a local silent installation, installed-file verification and uninstall
in an isolated test directory. GPU inference was not executed on the hosted
runners, which have no NVIDIA GPU.

The `artifacts.json` executable hash describes the loose build output. Tauri
temporarily changes `__TAURI_BUNDLE_TYPE_VAR_UNK` to
`__TAURI_BUNDLE_TYPE_VAR_NSS` when embedding the executable in an NSIS
installer, then restores the loose executable. Consequently their raw hashes
differ. Restoring only this marker in an extracted copy made all three
executable hashes match the manifests. Installer hashes need no normalization.

Local validation also passed `cargo check --workspace --all-features`,
`cargo test --workspace` (249 passed, 19 ignored), the TensorRT package tests
(38 passed, 4 ignored), PowerShell script validation and actionlint.
