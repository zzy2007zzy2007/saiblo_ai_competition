# PowerShell port of code/cpp_engine/build.sh (same flags, same defaults).
#
# Why this exists: build.sh targets MSYS/git-bash (paths like /c/mingw64/...),
# and this machine only has WSL bash, which cannot see C:/mingw64.  Keep the two
# in sync; build.sh stays the canonical documented interface.
#
# Usage:
#   pwsh -File code/cpp_engine/build.ps1                      # -> code/cpp_engine/native_game.pyd
#   pwsh -File code/cpp_engine/build.ps1 -Out _tmp/pyd_new/native_game.pyd
#   pwsh -File code/cpp_engine/build.ps1 -Opt -O2 -FpFlags "-ffp-contract=off"   # reproduce old build
#
# NEVER pass -march=native / -ffast-math / -Ofast (breaks bit-level equivalence;
# see docs/engine_optimization_study_20261212.md §5).
param(
    [string]$Out = "",
    [string]$Opt = "-O3",
    [string]$FpFlags = "-flto -ffp-contract=off"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$ce = Join-Path $repo "code/cpp_engine"
if ([string]::IsNullOrEmpty($Out)) { $Out = Join-Path $ce "native_game.pyd" }
# make relative -Out resolve against the repo root
if (-not [System.IO.Path]::IsPathRooted($Out)) { $Out = Join-Path $repo $Out }

$gxx = "C:\mingw64\bin\g++.exe"
$python = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$pbiPython = "D:/anaconda3/python.exe"
# gcc's assembler cannot create temp files under the non-ASCII user TEMP path
$env:TMP = "C:\gcc_tmp"
$env:TEMP = "C:\gcc_tmp"
New-Item -ItemType Directory -Force "C:\gcc_tmp" | Out-Null

$pyInc = & $python -c "import sysconfig; print(sysconfig.get_paths()['include'])"
$pyLibDir = & $python -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['data'], 'libs'))"
$pbiInc = & $pbiPython -c "import pybind11; print(pybind11.get_include())"
$pyVer = & $python -c "import sys; print(f'{sys.version_info.major}{sys.version_info.minor}')"

Write-Host "flags : $Opt $FpFlags"
Write-Host "out   : $Out"

$srcNames = @("game", "ant", "map", "building", "coin", "item", "operation", "aco",
              "comm_judger", "output")
# gcc/ld cannot handle this repo's non-ASCII path as an ABSOLUTE -o argument,
# so run from the repo root and pass repo-relative paths.
$relCe = "code/cpp_engine"
$files = @()
foreach ($s in $srcNames) { $files += "$relCe/src/$s.cpp" }
$files += "$relCe/m1_support.cpp"
$files += "$relCe/binding.cpp"
# Path.GetRelativePath is .NET Core only (this box runs PowerShell 5.1), so
# strip the repo prefix by hand; fall back to the absolute path if outside.
if ($Out.StartsWith($repo, [System.StringComparison]::OrdinalIgnoreCase)) {
    $relOut = $Out.Substring($repo.Length).TrimStart('\', '/').Replace('\', '/')
} else {
    $relOut = $Out.Replace('\', '/')
}

$flags = @("-std=c++17") + ($Opt -split '\s+' | Where-Object { $_ }) +
         ($FpFlags -split '\s+' | Where-Object { $_ }) +
         @("-fPIC", "-shared", "-I$pbiInc", "-I$pyInc", "-I$relCe/include") +
         $files + @("-L$pyLibDir", "-lpython$pyVer", "-o", $relOut)

Push-Location $repo
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"   # -flto prints a harmless warning to stderr
$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $gxx @flags 2>&1 | ForEach-Object { Write-Host "  $_" }
$rc = $LASTEXITCODE
$ErrorActionPreference = $prevEap
Pop-Location
if ($rc -ne 0) { throw "build failed (exit $rc)" }

$outDir = Split-Path -Parent $Out
foreach ($dll in "libgcc_s_seh-1.dll", "libstdc++-6.dll", "libwinpthread-1.dll") {
    Copy-Item -Force "C:\mingw64\bin\$dll" (Join-Path $outDir $dll) -ErrorAction SilentlyContinue
}
Write-Host ("built in {0:N1}s: {1}" -f $sw.Elapsed.TotalSeconds, $Out)
Write-Host ("sha256: " + (Get-FileHash $Out -Algorithm SHA256).Hash.ToLower())
