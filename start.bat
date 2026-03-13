@echo off
chcp 65001 >nul
echo ========================================
echo    AI模型微调平台 启动中...
echo ========================================
echo.

REM 检查Python环境
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到Python，请先安装Python 3.10+
    pause
    exit /b 1
)

REM 检查依赖
echo [1/2] 检查依赖...
pip install -r requirements.txt -q

echo [2/2] 启动服务...
echo.
echo  访问地址: http://localhost:8000
echo  按 Ctrl+C 停止服务
echo ========================================
echo.

python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload

pause

