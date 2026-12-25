# Optional one-time installation for a new machine. Rendering always stays offline.
param([string]$DataDir = (Join-Path $PSScriptRoot '../data'))
$ErrorActionPreference = 'Stop'
$dir = New-Item -ItemType Directory -Force -Path (Join-Path $DataDir 'identity')
$models = @{
    'face_detection_yunet/face_detection_yunet_2023mar.onnx' = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
    'face_recognition_sface/face_recognition_sface_2021dec.onnx' = '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'
}
foreach ($model in $models.Keys) {
    $dest = Join-Path $dir.FullName (Split-Path -Leaf $model)
    $file = $dest
    if (-not (Test-Path -LiteralPath $dest)) {
        $file = "$dest.partial"
        Invoke-WebRequest -Uri "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/$model" -OutFile $file
    }
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $models[$model]) {
        throw "SHA-256 incorrecto en $file"
    }
    if ($file -ne $dest) { Move-Item -LiteralPath $file -Destination $dest }
    Write-Output "Verificado $dest"
}
