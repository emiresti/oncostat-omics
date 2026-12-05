@echo off
title OncoStat-Omics - Translational Biostatistics Studio
cd /d "%~dp0"
echo ===============================================================
echo   OncoStat-Omics Biostatistics Workbench Starting...
echo   URL: http://127.0.0.1:8095
echo ===============================================================
start "" "http://127.0.0.1:8095"
python server.py
pause
