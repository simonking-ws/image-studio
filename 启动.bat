@echo off
chcp 65001 >nul 2>&1
title Image Studio
cd /d "%~dp0"

rem 优先使用已安装依赖的解释器，避免落到 PATH 里没有 PySide6 的 python
set "PY=python"
if exist "D:\Python\python_install\python.exe" set "PY=D:\Python\python_install\python.exe"

echo ============================================
echo   Image Studio - 智能抠图 / 换背景 / 证件照 / 智能擦除 / 换脸
echo ============================================
echo.

"%PY%" -c "import PySide6, rembg, cv2, numpy" 2>nul
if errorlevel 1 (
    echo [提示] 首次运行需要安装依赖，正在安装...
    "%PY%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo.
        echo [错误] 依赖安装失败，请手动执行：
        echo        pip install -r requirements.txt
        pause
        exit /b 1
    )
)

echo 正在启动...
"%PY%" main.py
if errorlevel 1 (
    echo.
    echo [错误] 启动失败，详细信息见日志：
    echo        %LOCALAPPDATA%\image-studio\logs\app.log
    pause
)
