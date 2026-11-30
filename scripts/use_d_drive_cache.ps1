# Redirect build/pip caches off the nearly-full C: drive.
$env:TEMP = "D:\dev-cache\temp"
$env:TMP = "D:\dev-cache\temp"
$env:PIP_CACHE_DIR = "D:\dev-cache\pip"
$env:TORCH_HOME = "D:\dev-cache\torch"
$env:HF_HOME = "D:\dev-cache\huggingface"
$env:ULTRALYTICS_CACHE_DIR = "D:\dev-cache\ultralytics"
# Separate from the user-level Ultralytics settings used by other projects.
$env:YOLO_CONFIG_DIR = "D:\dev-cache\ultralytics"

New-Item -ItemType Directory -Force -Path `
    $env:TEMP, $env:PIP_CACHE_DIR, $env:TORCH_HOME, $env:HF_HOME, $env:ULTRALYTICS_CACHE_DIR | Out-Null
