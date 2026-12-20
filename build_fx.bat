@echo off
cd /d "%~dp0"
set "HYTHON=%ProgramFiles%\Side Effects Software\Houdini 22.0.508\bin\hython.exe"
if not exist "%HYTHON%" set "HYTHON=hython"
"%HYTHON%" scripts\build_scene.py
if errorlevel 1 goto done
explorer "%CD%\output\houdini"
:done
pause
