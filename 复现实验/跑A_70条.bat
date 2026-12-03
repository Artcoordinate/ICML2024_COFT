@echo off
chcp 936 >nul
cd /d %~dp0
echo ==========================================
echo  COFT 扩展实验 A：70 条 x 2 模式 x 3 次
echo  预计 420 次调用，约 4 分钟，约 0.7 元
echo ==========================================
if "%DEEPSEEK_API_KEY%"=="" (
  set /p DEEPSEEK_API_KEY=请输入 DeepSeek API Key: 
)
D:\miniconda3\envs\nlp-seg\python.exe experiment.py run --samples 70
echo.
echo 跑完了。结果在 results70 目录。
pause
