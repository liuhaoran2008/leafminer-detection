@echo off
chcp 65001 >nul
title 潜叶蝇检测 - 单板方案
cd /d "%~dp0"

echo ╔══════════════════════════════════════════╗
echo ║     潜叶蝇检测系统 - 单板方案            ║
echo ║     一键启动 Web 服务器                  ║
echo ╚══════════════════════════════════════════╝
echo.

:: 1. 查找 Python
set PYTHON_CMD=
if not defined PYTHON_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PYTHON_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not defined PYTHON_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set PYTHON_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe
if not defined PYTHON_CMD if exist "C:\Python312\python.exe" set PYTHON_CMD=C:\Python312\python.exe
where python >nul 2>nul
if not defined PYTHON_CMD if %ERRORLEVEL%==0 set PYTHON_CMD=python
if not defined PYTHON_CMD if exist "d:\python-embed\python.exe" set PYTHON_CMD=d:\python-embed\python.exe

if not defined PYTHON_CMD (
    echo ❌ 未找到 Python
    echo   请安装: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo ✅ 使用: %PYTHON_CMD%

:: 2. 检查依赖
"%PYTHON_CMD%" -c "import flask, cv2, onnxruntime, numpy" 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo 📦 正在安装依赖...
    :: 优先用离线包
    if exist "dependencies\requirements.txt" (
        echo    检测到离线包，离线安装...
        "%PYTHON_CMD%" -m pip install --no-index --find-links dependencies -r dependencies/requirements.txt --quiet 2>&1
    )
    "%PYTHON_CMD%" -c "import flask, cv2, onnxruntime, numpy" 2>nul
    if %ERRORLEVEL% NEQ 0 (
        :: 在线安装
        echo    在线安装...
        "%PYTHON_CMD%" -m pip install flask opencv-python-headless onnxruntime numpy --quiet 2>&1
    )
    "%PYTHON_CMD%" -c "import flask, cv2, onnxruntime, numpy" 2>nul
    if %ERRORLEVEL% EQU 0 (
        echo ✅ 依赖安装完成
    ) else (
        echo ❌ 依赖安装失败，请手动安装
        pause
        exit /b 1
    )
) else (
    echo ✅ 依赖已就绪
)

:: 3. 检测摄像头
"%PYTHON_CMD%" -c "import cv2; cap=cv2.VideoCapture(0); print(cap.isOpened()); cap.release()" 2>nul | findstr "True" >nul
set HAS_CAM=%ERRORLEVEL%
if %HAS_CAM%==0 (
    echo ✅ 检测到摄像头
    set SOURCE=0
) else (
    echo ℹ️  未检测到摄像头，使用测试图片
    set SOURCE=runs\weights
    if not exist "%SOURCE%" (
        echo    使用 model 目录测试
        set SOURCE=model
    )
)

:: 4. 启动服务器
echo.
echo ╔══════════════════════════════════════════╗
echo ║  🚀 启动 Web 服务器...                   ║
echo ║                                          ║
echo ║  📡 http://127.0.0.1:5000               ║
echo ║                                          ║
echo ║  ❌ 关闭此窗口 = 停止服务                ║
echo ╚══════════════════════════════════════════╝
echo.

if "%SOURCE%"=="0" (
    "%PYTHON_CMD%" main_pi.py --source 0 --no-gpio
) else (
    "%PYTHON_CMD%" main_pi.py --source "%SOURCE%" --no-gpio
)

echo.
echo 服务已停止。
pause
