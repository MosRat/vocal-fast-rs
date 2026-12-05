param(
  [Parameter(Mandatory = $true)][string]$InputOnnx,
  [Parameter(Mandatory = $true)][string]$OutputOnnx,
  [string]$Python = (Join-Path $PSScriptRoot "../.venv/Scripts/python.exe")
)

# TensorRT-RTX is strongly typed.  Do not use a builder kFP16 flag; create a
# typed ONNX graph first, then parse it with compile-trt-pipeline.  This uses
# NVIDIA TensorRT Model Optimizer when it is installed in the project venv.
& $Python -m modelopt.onnx.autocast `
  --onnx_path $InputOnnx `
  --output_path $OutputOnnx
exit $LASTEXITCODE
