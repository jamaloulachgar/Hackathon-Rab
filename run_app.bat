@echo off
:: AgriConnect - Script de lancement de l'application Streamlit
:: Projet Rab'Hacks 2026

title AgriConnect - Diagnostic Maladies Tomate

echo.
echo  ============================================================
echo    AgriConnect - Diagnostic Maladies Tomate par IA
echo    Rab'Hacks 2026
echo  ============================================================
echo.

:: Aller dans le dossier du projet
cd /d "%~dp0"

:: Activer l'environnement virtuel si existant
if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activation de l'environnement virtuel...
    call .venv\Scripts\activate.bat
) else (
    echo [INFO] Pas de .venv detecte, utilisation de Python global
)

:: Verifier que streamlit est installe
python -c "import streamlit" 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [WARN] Streamlit non installe. Installation en cours...
    pip install -r requirements.txt
)

:: Verifier le modele
if exist "model\tomato_disease_model.h5" (
    echo [INFO] Modele entraine detecte - Mode IA actif
) else (
    echo [WARN] Modele non disponible - Mode DEMONSTRATION actif
    echo [INFO] Pour entrainer: python model\train.py --data_dir data_dir
)

echo.
echo [INFO] Demarrage de l'application...
echo [INFO] URL: http://localhost:8501
echo.
echo  Appuyez sur Ctrl+C pour arreter l'application
echo  ============================================================
echo.

:: Lancer Streamlit
streamlit run app.py --server.port 8501 --server.headless false

pause
