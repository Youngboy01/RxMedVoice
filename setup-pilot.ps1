$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
uv sync --frozen --python 3.11
if ($LASTEXITCODE) { throw "Project setup failed" }
uv pip install --python .venv/Scripts/python.exe --target local_asr --link-mode copy --no-deps vosk==0.3.45 cffi==2.0.0 pycparser srt==3.5.3 tqdm colorama
if ($LASTEXITCODE) { throw "Local speech setup failed" }
$zip = Join-Path $PSScriptRoot 'local_asr/english.zip'
if (!(Test-Path $zip)) {
    Invoke-WebRequest https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip -OutFile $zip
}
if ((Get-FileHash $zip).Hash -ne "30F26242C4EB449F948E42CB302DD7A686CB29A3423A8367F99FF41780942498") {
    throw "Unexpected English model checksum"
}
Expand-Archive -LiteralPath $zip -DestinationPath local_asr -Force
.venv/Scripts/python.exe -c "import listen"
if ($LASTEXITCODE) { throw "Speech model verification failed" }

