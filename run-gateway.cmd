@echo off
cd /d "%~dp0"
for /f "usebackq tokens=1,* delims==" %%a in (".env") do (
  if not "%%a"=="" if not "%%a:~0,1"=="#" set "%%a=%%b"
)
set "GATEWAY_CONFIG=gateway.yaml"
echo [gateway] starting on http://127.0.0.1:8090
"D:\001-conda\envs\assist_gen\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8090
