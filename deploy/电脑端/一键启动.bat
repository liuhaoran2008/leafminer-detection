@echo off
chcp 65001 >nul
title 潜叶蝇检测系统 - 电脑端工具
cd /d "%~dp0"

:: 尝试多个可能的 Python 路径 (优先有 tkinter + 软件包的标准 Python)
set PYTHON_CMD=
:: 方案1: 标准安装 (有 tkinter，需安装软件包)
if not defined PYTHON_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PYTHON_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not defined PYTHON_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set PYTHON_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe
if not defined PYTHON_CMD if exist "C:\Python312\python.exe" set PYTHON_CMD=C:\Python312\python.exe
if not defined PYTHON_CMD if exist "C:\Python311\python.exe" set PYTHON_CMD=C:\Python311\python.exe
:: 方案2: PATH 中的 python
where python >nul 2>nul
if not defined PYTHON_CMD if %ERRORLEVEL%==0 set PYTHON_CMD=python
:: 方案3: 嵌入式 Python (有软件包，无 tkinter，不可用 GUI)
if not defined PYTHON_CMD if exist "d:\python-embed\python.exe" set PYTHON_CMD=d:\python-embed\python.exe
:: 方案4: 更广泛的搜索
if not defined PYTHON_CMD for %%I in (python3.12 python3.11 python3 python) do (
    where %%I >nul 2>nul && set PYTHON_CMD=%%I && goto :found
)
:found

:: 把 Python 目录加入 PATH，确保子进程能找到
if defined PYTHON_CMD (
    for %%I in ("%PYTHON_CMD%") do set "PATH=%%~dpI;%PATH%"
)

if not defined PYTHON_CMD (
    echo ❌ 未找到 Python，请设置 PATH 或安装 Python
    echo    尝试安装: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo ✅ 使用: %PYTHON_CMD%
"%PYTHON_CMD%" start_pc.py
pause
