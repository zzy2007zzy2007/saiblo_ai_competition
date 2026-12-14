# Build A/B native_game.pyd variants for the engine optimization study.
#
#   base  : sources as committed at git HEAD (pristine official engine)
#   opt   : current working tree (record_output skip + fast Dijkstra heap)
#   opt3  : current working tree + -O3 -march=native -ffp-contract=off -flto
#   base3 : git HEAD sources     + -O3 -march=native -ffp-contract=off -flto
#
# Each variant lands in _tmp/prof/build/<name>/code/cpp_engine/native_game.pyd
# so verify_equiv.py --pyd-dir can import them one at a time (never in place,
# so the repo's tracked pyd is left untouched).
#
# Usage:  pwsh -File code/cpp_engine/prof/build_variants.ps1 [-Variants base,opt,opt3]
param(
    [string[]]$Variants = @("base", "opt", "opt3")
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot/../../..").Path
$gxx = "C:\mingw64\bin\g++.exe"
$python = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$pbiPython = "D:/anaconda3/python.exe"
$env:TMP = "C:\gcc_tmp"
$env:TEMP = "C:\gcc_tmp"
New-Item -ItemType Directory -Force "C:\gcc_tmp" | Out-Null

$pyInc = & $python -c "import sysconfig; print(sysconfig.get_paths()['include'])"
$pyLibDir = & $python -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['data'], 'libs'))"
$pbiInc = & $pbiPython -c "import pybind11; print(pybind11.get_include())"
$pyVer = & $python -c "import sys; print(f'{sys.version_info.major}{sys.version_info.minor}')"

$srcNames = @("game", "ant", "map", "building", "coin", "item", "operation", "aco",
              "comm_judger", "output")

foreach ($v in $Variants) {
    $root = Join-Path $repo "_tmp/prof/build/$v/code/cpp_engine"
    if (Test-Path $root) { Remove-Item -Recurse -Force $root }
    New-Item -ItemType Directory -Force $root | Out-Null
    if ($v -like "base*") {
        # pristine HEAD sources (archive to a file: piping through PowerShell
        # corrupts the binary tar stream)
        $tarball = Join-Path $repo "_tmp/prof/build/$v.tar"
        Push-Location $repo
        & git archive --format=tar -o $tarball HEAD code/cpp_engine/src `
            code/cpp_engine/include code/cpp_engine/m1_support.cpp code/cpp_engine/binding.cpp
        Pop-Location
        & tar -xf $tarball -C (Join-Path $repo "_tmp/prof/build/$v")
        Remove-Item -Force $tarball
    } else {
        Copy-Item -Recurse (Join-Path $repo "code/cpp_engine/src") $root
        Copy-Item -Recurse (Join-Path $repo "code/cpp_engine/include") $root
        Copy-Item (Join-Path $repo "code/cpp_engine/m1_support.cpp") $root
        Copy-Item (Join-Path $repo "code/cpp_engine/binding.cpp") $root
    }

    $cxx = @("-std=c++17", "-fPIC", "-shared")
    if ($v -match "3") {
        $cxx += @("-O3", "-march=native", "-ffp-contract=off", "-flto")
    } else {
        $cxx += @("-O2")
    }
    # NOTE: gcc/ld cannot handle the non-ASCII repo path as an ABSOLUTE -o
    # argument on this machine, so build from the repo root with relative paths.
    $rel = "_tmp/prof/build/$v/code/cpp_engine"
    $files = @()
    foreach ($s in $srcNames) { $files += "$rel/src/$s.cpp" }
    $files += "$rel/m1_support.cpp"
    $files += "$rel/binding.cpp"
    $out = "$rel/native_game.pyd"
    $args = $cxx + @("-I$pbiInc", "-I$pyInc", "-I$rel/include") + $files +
            @("-L$pyLibDir", "-lpython$pyVer", "-o", $out)
    Write-Host "== building $v -> $out"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Push-Location $repo
    # native stderr (e.g. the -flto serial-compilation warning) must not abort
    # the script under $ErrorActionPreference = "Stop"
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $gxx @args 2>&1 | ForEach-Object { Write-Host "   $_" }
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    Pop-Location
    if ($rc -ne 0) { throw "build $v failed (exit $rc)" }
    Write-Host ("   ok in {0:N1}s" -f $sw.Elapsed.TotalSeconds)
}
Write-Host "all variants built"
