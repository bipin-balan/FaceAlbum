@echo off
rem Starts FaceAlbum. The first run sets everything up. No arguments: opens the web app.
setlocal
set "FA_HOME=%~dp0"
set "FA_PY=%FA_HOME%.venv\Scripts\python.exe"
if exist "%FA_HOME%.venv\ready" goto run
echo Setting up FaceAlbum for first use...
if not exist "%FA_PY%" py -3 -m venv "%FA_HOME%.venv" || python -m venv "%FA_HOME%.venv" || goto failed
"%FA_PY%" -m pip install --disable-pip-version-check -r "%FA_HOME%requirements.txt" || goto failed
echo ok> "%FA_HOME%.venv\ready"
:run
set "PYTHONPATH=%FA_HOME%"
"%FA_PY%" -m facealbum %*
exit /b %errorlevel%
:failed
echo Setup failed. Check that Python 3.10 or newer is installed and you are online.
pause
exit /b 1
