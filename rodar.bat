@echo off
cd /d "%~dp0"
echo Iniciando Identificador de Furtos (pressione Q ou ESC na janela do video para sair)...
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 (
    echo.
    echo Ocorreu um erro na execucao.
    pause
)
