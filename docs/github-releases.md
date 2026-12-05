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
GitHub-hosted Windows runner as a one-day artifact. The Windows job installs
CUDA 13.4 with `scripts/ci/setup-cuda-ci.ps1`, verifies the installer's NVIDIA
Authenticode signature, installs nvcc/compiler dependencies, cudart/cuFFT
development files and NVTX 3 headers, and builds the application. NVTX is
header-only and adds no runtime DLL. The SDK artifact expires after
one day. Configure these repository variables:

- `TENSORRT_RTX_DOWNLOAD_URL`: an authorized NVIDIA TensorRT-RTX archive URL.
- `TENSORRT_RTX_DOWNLOAD_SHA256`: the exact SHA-256 of that archive.

An optional `NVIDIA_API_KEY` repository secret is sent as a bearer token when
the download endpoint requires it. The manual workflows accept
`tensorrt_url` and `tensorrt_sha256` inputs, which override the repository
variables. The URL must point to a `.zip`, `.tar.gz`, `.tgz`, or `.tar.zst`
archive containing the Windows SDK layout (`bin/`, `include/`, `lib/`, and
`doc/`). The downloader verifies the hash before extraction and checks the
TensorRT runtime DLL, headers, import library, and notice files.

The build copies the TensorRT SDK's `doc/Acknowledgements.txt` and
`doc/README.txt` into `licenses/tensorrt-rtx/`. Hosted CUDA installations
bundle NVIDIA's official CUDA EULA page as `licenses/cuda/EULA.html`, with a
`README` recording the toolkit version and license source. Local builds with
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

To include the optional TensorRT-RTX package, use the dispatch workflow with
the hosted download/build enabled. The repository variables described above
must be configured first:

```powershell
gh workflow run release-dispatch.yml --ref main `
  --field bump=patch `
  --field include_tensorrt=true `
  --field dry_run=false
gh run watch
```

For a packaging smoke test without publishing, run `release.yml` directly and
set both boolean inputs explicitly:

```powershell
gh workflow run release.yml --ref main `
  --field publish=false `
  --field include_tensorrt=true `
  --field tensorrt_url="$env:TENSORRT_RTX_DOWNLOAD_URL" `
  --field tensorrt_sha256="$env:TENSORRT_RTX_DOWNLOAD_SHA256"
gh run watch
```

## Publish a release

The default patch bump reads the synchronized version from the repository. An
exact version can be supplied instead; an optional `v` prefix is accepted:

```powershell
gh workflow run release-dispatch.yml --ref main `
  --field version=0.2.0 `
  --field dry_run=false
gh run watch
```

The workflow refuses to overwrite an existing tag. Once the tag push starts
`release.yml`, the final installer and checksum assets appear on the Release
page. The version helper can be used locally as well:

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
