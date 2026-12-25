#Requires -Version 5.1
<#
.SYNOPSIS
    Download the SraVaani 1.0 Q8_0 GGUF and import it into the local Hex app.

.DESCRIPTION
    Idempotent: re-running skips the import when Hex already knows the model,
    reuses a cached GGUF, and prints the resulting Hex model id.

    Environment overrides:
      HEX_BIN              Hex CLI executable (default: %APPDATA%\hex\bin\hex.com)
      AFFECTAR_CACHE_DIR   Cache directory (default: ~/.cache/affectar)
      SRAVAANI_MODEL_NAME  Display name in Hex (default: SraVaani-Q8)
      SRAVAANI_MODEL_URL   Download URL (default: the Hugging Face resolve URL)

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File speech_router\scripts\setup_hex_sravaani.ps1
#>
[CmdletBinding()]
param(
    [string]$HexBin = $env:HEX_BIN,
    [string]$CacheDir = $env:AFFECTAR_CACHE_DIR,
    [string]$ModelName = $(if ($env:SRAVAANI_MODEL_NAME) { $env:SRAVAANI_MODEL_NAME } else { "SraVaani-Q8" }),
    [string]$ModelUrl = $(if ($env:SRAVAANI_MODEL_URL) { $env:SRAVAANI_MODEL_URL } else { "https://huggingface.co/V3SPER/sravaani-1.0-gguf/resolve/main/sravaani-1.0-Q8_0.gguf" }),
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ExpectedModelId = "custom-4d5a80ac254fcd52"
if (-not $CacheDir) { $CacheDir = Join-Path $HOME ".cache\affectar" }
$ModelPath = Join-Path $CacheDir "sravaani-1.0-Q8_0.gguf"

function Test-GgufFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        $stream = [System.IO.File]::OpenRead($Path)
        try {
            $buffer = New-Object byte[] 4
            $read = $stream.Read($buffer, 0, 4)
            if ($read -lt 4) { return $false }
            return ([System.Text.Encoding]::ASCII.GetString($buffer) -eq "GGUF")
        } finally {
            $stream.Dispose()
        }
    } catch {
        return $false
    }
}

function Invoke-Hex {
    # Runs the Hex CLI and returns @{ ExitCode = <int>; Output = <string> }.
    # Native stderr must not become a terminating error under Windows PowerShell 5.1.
    param([string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $lines = & $HexBin @Arguments 2>&1 | ForEach-Object { "$_" }
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    return @{ ExitCode = $exitCode; Output = (($lines -join "`n").Trim()) }
}

# --- 1. Locate the Hex CLI ---------------------------------------------------
if (-not $HexBin) {
    $appData = $env:APPDATA
    if (-not $appData) { $appData = Join-Path $HOME "AppData\Roaming" }
    $candidate = Join-Path $appData "hex\bin\hex.com"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
        $HexBin = $candidate
    } else {
        $command = Get-Command "hex.com", "hex" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($command) { $HexBin = $command.Source }
    }
}
if (-not $HexBin) {
    throw "Hex CLI not found. Install Hex 3.x (expected at `$env:APPDATA\hex\bin\hex.com), add hex to PATH, or pass -HexBin."
}

# --- 2. Skip everything when Hex already has the model -----------------------
# `hex model list --json` reads the local model store without starting Hex.
$list = Invoke-Hex -Arguments @("model", "list", "--json")
if ($list.Output) {
    try {
        $parsed = $list.Output | ConvertFrom-Json
        $existing = @($parsed.models) | Where-Object { $_.id -eq $ExpectedModelId -and $_.installed -ne $false } | Select-Object -First 1
        if ($existing) {
            Write-Host "SraVaani is already registered in Hex; skipping download and import."
            Write-Host "SraVaani model ready. Model id: $ExpectedModelId"
            return
        }
    } catch {
        Write-Verbose "Could not parse 'hex model list --json'; continuing with import."
    }
}

# --- 3. Download the GGUF into the cache (unless a valid copy exists) --------
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
if ((Test-GgufFile $ModelPath) -and -not $Force) {
    Write-Host "Using cached GGUF: $ModelPath"
} else {
    $tmp = "$ModelPath.part"
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force }
    Write-Host "Downloading SraVaani Q8_0 GGUF (this can take a while) from Hugging Face..."
    if ($PSVersionTable.PSEdition -eq "Desktop") {
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        } catch {
            Write-Verbose "Could not enable TLS 1.2 explicitly: $($_.Exception.Message)"
        }
    }
    $previousProgress = $ProgressPreference
    $ProgressPreference = "SilentlyContinue" # much faster Invoke-WebRequest on Windows PowerShell 5.1
    try {
        Invoke-WebRequest -Uri $ModelUrl -OutFile $tmp -UseBasicParsing
    } catch {
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force }
        throw "Download failed: $($_.Exception.Message)"
    } finally {
        $ProgressPreference = $previousProgress
    }
    if (-not (Test-GgufFile $tmp)) {
        Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
        throw "Downloaded file is not a GGUF file (bad URL or interrupted download)."
    }
    Move-Item -LiteralPath $tmp -Destination $ModelPath -Force
    Write-Host "Saved $ModelPath"
}

# --- 4. Import into Hex -------------------------------------------------------
# Hex copies the GGUF into its own model store and prints the resulting model id.
Write-Host "Importing into Hex as '$ModelName'..."
$result = Invoke-Hex -Arguments @("model", "import", $ModelPath, "--name", $ModelName)
$match = [regex]::Match($result.Output, "custom-[0-9a-f]{8,}")
$modelId = if ($match.Success) { $match.Value } else { "" }

if ($result.ExitCode -ne 0) {
    if ($result.Output -match "already\s+(exists|imported|present|registered)") {
        Write-Host "Hex reports the model is already imported; reusing it."
        $global:LASTEXITCODE = 0 # the non-zero CLI exit is expected on this benign path
    } else {
        if ($result.Output) { [Console]::Error.WriteLine($result.Output) }
        throw "hex model import failed (exit code $($result.ExitCode))."
    }
}

if (-not $modelId) { $modelId = $ExpectedModelId }
if ($modelId -ne $ExpectedModelId) {
    Write-Host "note: Hex reported model id '$modelId' (expected '$ExpectedModelId')."
    Write-Host "      Start the router with HEX_INDIC_MODEL=$modelId if they differ."
}
Write-Host "SraVaani model ready. Model id: $modelId"
