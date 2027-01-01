@echo off
cd /d "%~dp0"
py -3.12 --version >nul 2>&1
if errorlevel 1 (
 echo Python 3.12 est requis. Installez-le puis relancez ce script.
 pause
 exit /b 1
)
py -3.12 -m venv .venv || goto :error
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
".venv\Scripts\python.exe" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu || goto :error
echo Installation reussie. Lancez LANCER_WINDOWS.bat.
pause
exit /b 0
:error
echo Installation interrompue. Lisez le message d'erreur et relancez apres correction.
pause
exit /b 1
