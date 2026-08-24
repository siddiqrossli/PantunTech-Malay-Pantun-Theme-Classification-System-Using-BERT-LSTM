$ROOT = "E:\LAPTOP\UITM PROJECT\PANTUN THEME CLASSIFICATION SYSTEM USING LSTM AND TRANSFORMER MODEL(BERT)\CSC575 Pantun Classification\pantun-theme-classifier"

$PYTHON = "E:\venvs\pantun\Scripts\python.exe"

Write-Host "Starting Pantun Theme Classification System..." -ForegroundColor Cyan

Write-Host "Starting backend..." -ForegroundColor Yellow

Start-Process powershell.exe -ArgumentList "-NoExit", "-Command", "cd '$ROOT\backend'; & '$PYTHON' -m uvicorn main:app --host 127.0.0.1 --port 8000"

Start-Sleep -Seconds 3

Write-Host "Starting frontend..." -ForegroundColor Yellow

Start-Process powershell.exe -ArgumentList "-NoExit", "-Command", "cd '$ROOT\frontend'; npm.cmd run dev"

Start-Sleep -Seconds 5

Write-Host ""
Write-Host "======================================" -ForegroundColor Green
Write-Host "Pantun System Started" -ForegroundColor Green
Write-Host "Backend:  http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "Frontend: http://localhost:3000" -ForegroundColor Green
Write-Host "======================================" -ForegroundColor Green

Start-Process "http://localhost:3000"