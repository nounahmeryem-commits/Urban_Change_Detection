@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Executez INSTALLER_WINDOWS.bat en premier.
 pause
 exit /b 1
)
echo Ouvrir http://127.0.0.1:8000 dans votre navigateur lorsque le serveur demarre.
echo Gardez cette fenetre ouverte. Ctrl+C pour arreter.
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
