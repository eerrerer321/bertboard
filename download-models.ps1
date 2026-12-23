# Downloads the files the offline scorer needs into local\ (about 104 MB). Versions are pinned and checked.
param([string]$Destination = (Join-Path $PSScriptRoot 'local'))
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072
$bert = 'https://huggingface.co/Xenova/bert-base-chinese/resolve/18b8e1c8e40928dbaa1f7e7f49a4c64c94f6785b'
$files = @(
    @{ Path = 'models\bert-base-int8\model_int8.onnx'; Url = "$bert/onnx/model_int8.onnx"; Hash = 'd0d6f3f5b6221428f072c7c9751a385427389567a581132366f32722aecf961f' },
    @{ Path = 'models\bert-base-int8\vocab.txt'; Url = "$bert/vocab.txt"; Hash = '45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c' },
    @{ Path = 'bpmf\BPMFBase.txt'; Url = 'https://raw.githubusercontent.com/openvanilla/McBopomofo/7010e4cc90c13d449050d14e70a6881e854625db/Source/Data/BPMFBase.txt'; Hash = '0acea11158afb2d4bf6e81729b427c3807c377c9656f6438221ac510ccae29bd' }
)
foreach ($f in $files) {
    $target = Join-Path $Destination $f.Path
    if ((Test-Path $target) -and (Get-FileHash $target).Hash -eq $f.Hash) { Write-Output "ok       $($f.Path)"; continue }
    New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
    Invoke-WebRequest $f.Url -OutFile "$target.part" -UseBasicParsing
    if ((Get-FileHash "$target.part").Hash -ne $f.Hash) { Remove-Item "$target.part"; throw "Checksum mismatch: $($f.Path)" }
    Move-Item -Force "$target.part" $target
    Write-Output "download $($f.Path)"
}
