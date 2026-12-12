# Which llama.cpp build the Console runs under one root. Same order as
# core/llama_engine.py: the folder named in llama.cpp\current.txt, then the
# previous build\bin layout. Returns nothing when there is no engine.
function Get-LlamaEngineBinary {
    param([Parameter(Mandatory)][string]$Root)

    $base = Join-Path $Root 'llama.cpp'
    $folders = @()
    $pointer = Join-Path $base 'current.txt'
    if (Test-Path -LiteralPath $pointer -PathType Leaf) {
        $named = ([string](Get-Content -LiteralPath $pointer -Raw)).Trim()
        if ($named) { $folders += $named }
    }
    $folders += 'build\bin\Release', 'build\bin'
    foreach ($folder in $folders) {
        $candidate = Join-Path (Join-Path $base $folder) 'llama-server.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
}
