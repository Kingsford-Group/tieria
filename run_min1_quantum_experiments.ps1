$ErrorActionPreference = "Stop"

function Run-Experiment {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Name,
        [Parameter(Mandatory = $true)]
        [string[]] $PythonArgs
    )

    $logDir = "virtue_min1_logs"
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $logPath = Join-Path $logDir "$Name.log"

    "=== $Name started $(Get-Date -Format o) ===" | Out-File -FilePath $logPath -Encoding utf8
    & python @PythonArgs >> $logPath 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
    "=== $Name finished $(Get-Date -Format o) ===" | Out-File -FilePath $logPath -Append -Encoding utf8
}

Run-Experiment "scale_k_L12_calls20_iters60_5trial" @(
    "virtue\experiment1_performance.py",
    "--ks", "2,3,4",
    "--lengths", "12",
    "--num-sequences", "3",
    "--trials", "5",
    "--eval-qubits", "3",
    "--max-grover-iters", "60",
    "--max-calls", "20",
    "--seed", "12345",
    "--output-dir", "virtue_min1_scale_k_L12_calls20_iters60_5trial_out",
    "--no-warmup"
)

Run-Experiment "scale_L_calls20_iters60_5trial" @(
    "virtue\experiment1_performance.py",
    "--ks", "2",
    "--lengths", "5,8,12,16",
    "--num-sequences", "3",
    "--trials", "5",
    "--eval-qubits", "3",
    "--max-grover-iters", "60",
    "--max-calls", "20",
    "--seed", "12345",
    "--output-dir", "virtue_min1_scale_L_calls20_iters60_5trial_out",
    "--no-warmup"
)

Run-Experiment "scale_N_3_6_calls20_iters60_5trial" @(
    "virtue\experiment1_performance.py",
    "--ks", "2",
    "--lengths", "8",
    "--num-sequences", "3,4,5,6",
    "--trials", "5",
    "--eval-qubits", "3",
    "--max-grover-iters", "60",
    "--max-calls", "20",
    "--seed", "12345",
    "--output-dir", "virtue_min1_scale_N_3_6_calls20_iters60_5trial_out",
    "--no-warmup"
)

Run-Experiment "scale_kL16_calls40_iters120_5trial" @(
    "virtue\experiment1_performance.py",
    "--ks", "3,4",
    "--lengths", "16",
    "--num-sequences", "3",
    "--trials", "5",
    "--eval-qubits", "3",
    "--max-grover-iters", "120",
    "--max-calls", "40",
    "--seed", "12345",
    "--output-dir", "virtue_min1_scale_kL16_calls40_iters120_5trial_out",
    "--no-warmup"
)

Run-Experiment "scale_N7_calls40_iters120_5trial" @(
    "virtue\experiment1_performance.py",
    "--ks", "2",
    "--lengths", "8",
    "--num-sequences", "7",
    "--trials", "5",
    "--eval-qubits", "3",
    "--max-grover-iters", "120",
    "--max-calls", "40",
    "--seed", "12345",
    "--output-dir", "virtue_min1_scale_N7_calls40_iters120_5trial_out",
    "--no-warmup"
)

Run-Experiment "scale_N8_calls40_iters120_5trial" @(
    "virtue\experiment1_performance.py",
    "--ks", "2",
    "--lengths", "8",
    "--num-sequences", "8",
    "--trials", "5",
    "--eval-qubits", "3",
    "--max-grover-iters", "120",
    "--max-calls", "40",
    "--seed", "112345",
    "--output-dir", "virtue_min1_scale_N8_calls40_iters120_5trial_out",
    "--no-warmup"
)
