@echo off
setlocal
python.exe -X utf8 -B "%~dp0qwen4-start.py" %*
exit /b %errorlevel%
