<#
.SYNOPSIS
  One entry point for the face3d containers.
.EXAMPLE
  .\scripts\run.ps1 build all
  .\scripts\run.ps1 samples
  .\scripts\run.ps1 weights deca
  .\scripts\run.ps1 run 3ddfa
  .\scripts\run.ps1 run deca
  .\scripts\run.ps1 compare
  .\scripts\run.ps1 test
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("build", "samples", "weights", "run", "compare", "test")]
    [string]$Command,
    [Parameter(Position = 1)]
    [string]$Target,
    [ValidateSet("cpu", "cuda")]
    [string]$Device   # default depends on the method
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$defaultDevice = [ordered]@{ "3ddfa" = "cpu"; "deca" = "cuda" }
$methods = @($defaultDevice.Keys)

function Invoke-Docker {
    # Docker writes progress to stderr. Under "Stop", Windows PowerShell 5.1 treats that as
    # fatal when output is redirected, so rely on the exit code instead.
    $ErrorActionPreference = "Continue"
    docker @args
    if ($LASTEXITCODE -ne 0) { throw "docker $($args[0]) failed with exit code $LASTEXITCODE" }
}

function Invoke-Tools {
    Invoke-Docker run --rm -v "${root}:/work" face3d/tools python @args
}

switch ($Command) {
    "build" {
        $names = if (-not $Target -or $Target -eq "all") { $methods + "tools" } else { @($Target) }
        foreach ($name in $names) {
            Invoke-Docker build -t "face3d/$name" (Join-Path $root "docker\$name")
        }
    }
    "samples" {
        # Sample images from the upstream repos, pinned. Not committed: add your own photos here too.
        $tddfa = "https://raw.githubusercontent.com/cleardusk/3DDFA_V2/1b6c67601abffc1e9f248b291708aef0e43b55ae/examples/inputs"
        $deca = "https://raw.githubusercontent.com/YadiraF/DECA/a11554ae2a2b0f3998cf1fa94dd4db03babb34a2/TestSamples"
        $samples = [ordered]@{
            "01_frontal.jpg"    = "$deca/examples/IMG_0392_inputs.jpg"
            "02_profile.jpg"    = "$deca/AFLW2000/image00181.jpg"
            "03_expression.png" = "$deca/examples/image02673.png"
            "04_glasses.jpg"    = "$tddfa/JianzhuGuo.jpg"
            "05_lowlight.jpg"   = "$deca/AFLW2000/image00302.jpg"
        }
        $folder = Join-Path $root "data\inputs"
        foreach ($name in $samples.Keys) {
            Invoke-WebRequest -UseBasicParsing -Uri $samples[$name] -OutFile (Join-Path $folder $name)
            Write-Host "data/inputs/$name"
        }
    }
    "weights" {
        if ($Target -ne "deca") { throw "Only 'deca' has weights to download: .\scripts\run.ps1 weights deca" }
        $file = Join-Path $root "data\weights\deca\deca_model.tar"
        if (Test-Path $file) { Write-Host "Already there: $file"; break }
        New-Item -ItemType Directory -Force (Split-Path -Parent $file) | Out-Null
        # Official link from upstream's fetch_data.sh. Downloaded to .part so a broken download isn't kept.
        Invoke-Docker run --rm -v "${root}:/work" face3d/deca `
            gdown 1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje -O /work/data/weights/deca/deca_model.tar.part
        if (-not (Test-Path "$file.part")) { throw "Download failed. See data/weights/README.md." }
        Move-Item "$file.part" $file
    }
    "run" {
        if ($methods -notcontains $Target) { throw "Unknown method '$Target'. Available: $($methods -join ', ')" }
        if (-not $Device) { $Device = $defaultDevice[$Target] }
        $gpu = if ($Device -eq "cuda") { @("--gpus", "all") } else { @() }
        Invoke-Docker run --rm @gpu -v "${root}:/work" -w /work "face3d/$Target" `
            python "/work/runners/run_$Target.py" --input /work/data/inputs --output "/work/outputs/$Target" --device $Device
    }
    "compare" {
        Invoke-Tools tools/normalize_mesh.py outputs
        Invoke-Tools tools/render_preview.py outputs
        Invoke-Tools tools/compare.py outputs
    }
    "test" {
        Invoke-Tools -m pytest tests -q -p no:cacheprovider
    }
}
