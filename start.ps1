param(
    [switch]$NoBrowser
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = "Stop"

# Безопасно определяем корень проекта даже при запуске не из папки скрипта
$projectRoot = if ($PSScriptRoot) {
    $PSScriptRoot
} elseif (Test-Path (Join-Path (Get-Location).Path "backend\main.py")) {
    (Get-Location).Path
} else {
    "D:\диплом\gramota"
}

$backendDir = Join-Path $projectRoot "backend"
$frontendDir = Join-Path $projectRoot "frontend"
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "[ОШИБКА] Не найдено окружение .venv: $venvPython" -ForegroundColor Red
    Read-Host "Нажмите Enter для выхода"
    exit 1
}

if (-not (Test-Path (Join-Path $frontendDir "node_modules"))) {
    Write-Host "[ОШИБКА] Не найдена папка node_modules в $frontendDir" -ForegroundColor Red
    Write-Host "Выполните в папке frontend команду: npm install" -ForegroundColor Yellow
    Read-Host "Нажмите Enter для выхода"
    exit 1
}

function Stop-PortListener {
    param([int]$Port)
    $pids = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    foreach ($procId in $pids) {
        if ($procId -and $procId -gt 4) {
            Write-Host "Освобождаю порт $Port (PID $procId)..." -ForegroundColor DarkYellow
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "==================================================" -ForegroundColor DarkGray
Write-Host "  Gramota — локальный запуск (8000 + 5173)" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor DarkGray

# Кэши моделей строго на диске D:, чтобы не забивать C:
$hfCache = Join-Path $backendDir "cache\hf"
$ollamaModels = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { "D:\ollama_new\models" }

# Запускаем Ollama в фоне, если сервис ещё не поднят и бинарник найден
if (-not (Get-Process -Name "ollama" -ErrorAction SilentlyContinue)) {
    $ollamaCmd = Get-Command "ollama" -ErrorAction SilentlyContinue
    if ($ollamaCmd) {
        Write-Host "Запуск фонового сервиса Ollama (модели: $ollamaModels)..." -ForegroundColor Cyan
        $env:OLLAMA_MODELS = $ollamaModels
        Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Minimized
    }
}

Stop-PortListener -Port 8000
Stop-PortListener -Port 5173
Start-Sleep -Milliseconds 400

Write-Host "1/3 Запуск бэкенда FastAPI (порт 8000)..." -ForegroundColor Cyan
$backendRunner = @"
[Console]::Title = 'Gramota Backend (127.0.0.1:8000)'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
`$env:HF_HOME = '$hfCache'
`$env:OLLAMA_MODELS = '$ollamaModels'
Set-Location '$backendDir'
& '$venvPython' -m uvicorn main:app --host 127.0.0.1 --port 8000
Write-Host ''
Write-Host 'Бэкенд остановлен.' -ForegroundColor Yellow
pause
"@
$backendCmdBytes = [System.Text.Encoding]::Unicode.GetBytes($backendRunner)
$backendEncoded = [Convert]::ToBase64String($backendCmdBytes)
Start-Process -FilePath "powershell.exe" -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", $backendEncoded

Write-Host "2/3 Запуск фронтенда React + Vite (порт 5173)..." -ForegroundColor Cyan
$npmCmd = (Get-Command "npm.cmd" -ErrorAction SilentlyContinue).Source
if (-not $npmCmd) { $npmCmd = "npm.cmd" }
$frontendRunner = @"
[Console]::Title = 'Gramota Frontend (127.0.0.1:5173)'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location '$frontendDir'
& '$npmCmd' run dev -- --host 127.0.0.1 --port 5173
Write-Host ''
Write-Host 'Фронтенд остановлен.' -ForegroundColor Yellow
pause
"@
$frontendCmdBytes = [System.Text.Encoding]::Unicode.GetBytes($frontendRunner)
$frontendEncoded = [Convert]::ToBase64String($frontendCmdBytes)
Start-Process -FilePath "powershell.exe" -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", $frontendEncoded

Write-Host "3/3 Ожидание загрузки словаря (1.54M слов) и серверов..." -ForegroundColor Cyan
$backendReady = $false
$frontendReady = $false
$startedAt = Get-Date
$deadline = $startedAt.AddSeconds(120)
$lastPrintSec = -1

while ((Get-Date) -lt $deadline) {
    if (-not $backendReady) {
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/" -UseBasicParsing -TimeoutSec 3
            if ($resp.StatusCode -eq 200) {
                $backendReady = $true
                Write-Host "  [+] Бэкенд 8000 готов!" -ForegroundColor Green
            }
        } catch {}
    }
    if (-not $frontendReady) {
        try {
            $respF = Invoke-WebRequest -Uri "http://127.0.0.1:5173/" -UseBasicParsing -TimeoutSec 3
            if ($respF.StatusCode -eq 200) {
                $frontendReady = $true
                Write-Host "  [+] Фронтенд 5173 готов!" -ForegroundColor Green
            }
        } catch {}
    }
    if ($backendReady -and $frontendReady) { break }
    $sec = [int]((Get-Date) - $startedAt).TotalSeconds
    if ($sec -gt 0 -and ($sec % 5 -eq 0) -and $sec -ne $lastPrintSec) {
        $lastPrintSec = $sec
        Write-Host "  ... ждём загрузки индекса ($sec с)" -ForegroundColor DarkGray
    }
    Start-Sleep -Seconds 1
}

if (-not ($backendReady -and $frontendReady)) {
    Write-Host "[ПРЕДУПРЕЖДЕНИЕ] Не все сервисы ответили за 120 сек (backend=$backendReady, frontend=$frontendReady)." -ForegroundColor Yellow
    Write-Host "Проверьте открытые окна 'Gramota Backend' и 'Gramota Frontend'." -ForegroundColor Yellow
    exit 1
}

Write-Host ""
Write-Host "[ГОТОВО] Оба сервера работают!" -ForegroundColor Green
Write-Host "  Сайт:    http://127.0.0.1:5173" -ForegroundColor White
Write-Host "  API:     http://127.0.0.1:8000/docs" -ForegroundColor White

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:5173"
}
