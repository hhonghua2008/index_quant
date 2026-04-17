# 1. 强制进入工作目录
Set-Location -Path "C:\Users\ann10\Documents\trae_projects\end2end"

# 2. 定义一个简单的调试函数
function Log-Debug($msg) {
     $timestamp = Get-Date -Format "HH:mm:ss"
     Write-Host "[$timestamp] $msg"
     "[$timestamp] $msg" | Out-File "debug_trigger.log" -Append
}
Log-Debug "脚本开始执行..."

# 检查当前日期是否为工作日（周一到周五）
$today = Get-Date
$dayOfWeek = $today.DayOfWeek

# 项目目录和日志目录（可按需修改）
$ProjectDir = if ($PSScriptRoot) { $PSScriptRoot } else { "C:\Users\ann10\Documents\trae_projects\end2end" }
$LogDir = "C:\Users\ann10\holds_data\logs"  # 或 "$ProjectDir\logs"

# 加载 .env 到环境变量（供 notify.py 使用）
$envPath = Join-Path $ProjectDir ".env"
if (Test-Path $envPath) {
    Get-Content $envPath -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line -match '^([^=]+)=(.*)$') {
            $key = $matches[1].Trim()
            $val = $matches[2].Trim().Trim('"').Trim("'")
            if ($key) { Set-Item -Path "Env:$key" -Value $val -Force }
        }
    }
}

# 只有周一到周五才执行交易程序
if ($dayOfWeek -ge 1 -and $dayOfWeek -le 5) {
    $current_date = $today.ToString("yyyyMMdd")
    Set-Location $ProjectDir
    $env:NOTIFY_TITLE = "Trader"

    # 发送启动通知（.env 中配置 DINGTALK_WEBHOOK 等后生效）
    python scripts/notify.py start

    # 执行交易程序
    python service/main.py --config yamls/service/service.yaml --log "$LogDir\$current_date.log"
    $exitCode = $LASTEXITCODE

    # 发送完成通知（成功时若有结构化结果文件则发送交易明细）
    if ($exitCode -eq 0) {
        $resultFile = "$LogDir\${current_date}_trader_result.json"
        if (Test-Path $resultFile) {
            python scripts/notify.py trade_result $resultFile
        } else {
            python scripts/notify.py success "Trader 执行完成"
        }
    } else {
        python scripts/notify.py failure "退出码: $exitCode，详见日志 $LogDir\$current_date.log"
    }

    exit $exitCode
} else {
    Write-Host "今天不是工作日，跳过执行"
}
# 在脚本最后加上这个
Write-Host "任务完成，窗口将在 10 秒后自动关闭..."
Start-Sleep -Seconds 10
exit
