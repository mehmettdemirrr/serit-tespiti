@echo off
chcp 65001 >nul
rem Şerit tespiti web arayüzü: çift tıklayınca tarayıcıda açılır, kapatmak için bu pencereyi kapatın.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Sanal ortam bulunamadı. Önce proje klasöründe bir kez şunları çalıştırın:
  echo     py -3.11 -m venv .venv
  echo     .venv\Scripts\activate
  echo     pip install -r requirements.txt
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m lane.web %*
pause
