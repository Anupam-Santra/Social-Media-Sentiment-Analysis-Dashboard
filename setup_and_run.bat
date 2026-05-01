@echo off
setlocal enabledelayedexpansion

:: ============================================================
:: Social Media Sentiment Analysis Dashboard
:: One-Click Setup and Run Script (Windows)
:: Double-click this file to get started!
:: ============================================================

title Social Media Sentiment Analysis Dashboard - Setup

color 0A
echo.
echo  ============================================================
echo   Social Media Sentiment Analysis Dashboard
echo   One-Click Setup and Run Script
echo  ============================================================
echo.
echo  This script will:
echo    1. Check Python installation
echo    2. Create virtual environment
echo    3. Install PyTorch with CUDA support
echo    4. Install all dependencies
echo    5. Let you choose what to run
echo.
echo  ============================================================
echo.
pause

:: ============================================================
:: STEP 1 - CHECK PYTHON
:: ============================================================
echo.
echo  [STEP 1/4]  Checking Python installation...
echo.

python --version >nul 2>&1
if errorlevel 1 (
    color 0C
    echo  ERROR: Python is not installed or not in PATH!
    echo.
    echo  Please install Python 3.10 or higher from:
    echo  https://www.python.org/downloads/
    echo.
    echo  IMPORTANT: During installation, check the box that says
    echo  "Add Python to PATH"
    echo.
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo  Python found: version %PYTHON_VERSION%
echo.

:: ============================================================
:: STEP 2 - CREATE VIRTUAL ENVIRONMENT
:: ============================================================
echo  [STEP 2/4]  Setting up virtual environment...
echo.

if exist "venv\" (
    echo  Virtual environment already exists. Skipping creation.
) else (
    echo  Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        color 0C
        echo  ERROR: Failed to create virtual environment!
        pause
        exit /b 1
    )
    echo  Virtual environment created successfully.
)

:: Activate virtual environment
echo  Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    color 0C
    echo  ERROR: Failed to activate virtual environment!
    pause
    exit /b 1
)
echo  Virtual environment activated.
echo.

:: ============================================================
:: STEP 3 - INSTALL PYTORCH WITH CUDA
:: ============================================================
echo  [STEP 3/4]  Installing PyTorch with CUDA 12.1 support...
echo  (This is ~2.5 GB - may take a few minutes depending on internet speed)
echo.

:: Check if torch is already installed with CUDA
python -c "import torch; assert torch.cuda.is_available(), 'no cuda'" >nul 2>&1
if errorlevel 1 (
    echo  Installing PyTorch with CUDA 12.1...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    if errorlevel 1 (
        color 0C
        echo  ERROR: Failed to install PyTorch!
        echo  Check your internet connection and try again.
        pause
        exit /b 1
    )
    echo  PyTorch with CUDA installed successfully.
) else (
    echo  PyTorch with CUDA already installed. Skipping.
)
echo.

:: ============================================================
:: STEP 4 - INSTALL REQUIREMENTS
:: ============================================================
echo  [STEP 4/4]  Installing project dependencies...
echo  (This may take a few minutes)
echo.

pip install -r requirements.txt
if errorlevel 1 (
    color 0C
    echo  ERROR: Failed to install dependencies!
    echo  Check your internet connection and try again.
    pause
    exit /b 1
)
echo.
echo  All dependencies installed successfully.
echo.

:: ============================================================
:: GPU CHECK
:: ============================================================
echo  ============================================================
echo   GPU STATUS CHECK
echo  ============================================================
echo.
python -c "import torch; print('  CUDA Available : ' + str(torch.cuda.is_available())); print('  GPU Name       : ' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU detected - will use CPU'))"
echo.

:: ============================================================
:: DATASET CHECK
:: ============================================================
echo  ============================================================
echo   DATASET CHECK
echo  ============================================================
echo.

if exist "data\training.1600000.processed.noemoticon.csv" (
    echo  Dataset found! Ready to preprocess.
) else (
    color 0E
    echo  WARNING: Dataset NOT found!
    echo.
    echo  Before running preprocessing, please:
    echo    1. Go to: https://www.kaggle.com/datasets/kazanova/sentiment140
    echo    2. Download the dataset
    echo    3. Extract the ZIP file
    echo    4. Place "training.1600000.processed.noemoticon.csv"
    echo       inside the "data\" folder of this project
    echo.
    color 0A
)

:: ============================================================
:: MAIN MENU
:: ============================================================
:MENU
echo.
echo  ============================================================
echo   WHAT WOULD YOU LIKE TO DO?
echo  ============================================================
echo.
echo    [1]  Run Full Pipeline (Preprocess + Train + Evaluate)
echo    [2]  Preprocess Data Only
echo    [3]  Train Model Only
echo    [4]  Evaluate Model Only
echo    [5]  Launch Dashboard
echo    [6]  Run Demo Predictions
echo    [7]  Exit
echo.
echo  ============================================================
echo.
set /p CHOICE="  Enter your choice (1-7): "

if "%CHOICE%"=="1" goto FULL_PIPELINE
if "%CHOICE%"=="2" goto PREPROCESS
if "%CHOICE%"=="3" goto TRAIN
if "%CHOICE%"=="4" goto EVALUATE
if "%CHOICE%"=="5" goto DASHBOARD
if "%CHOICE%"=="6" goto PREDICT
if "%CHOICE%"=="7" goto EXIT

echo  Invalid choice. Please enter a number between 1 and 7.
goto MENU

:: ============================================================
:: OPTION 1 - FULL PIPELINE
:: ============================================================
:FULL_PIPELINE
echo.
echo  ============================================================
echo   RUNNING FULL PIPELINE
echo   Preprocess → Train (~25-35 min) → Evaluate
echo  ============================================================
echo.

if not exist "data\training.1600000.processed.noemoticon.csv" (
    color 0C
    echo  ERROR: Dataset not found in data\ folder!
    echo  Please download it from Kaggle first.
    echo  See data\README.md for instructions.
    color 0A
    pause
    goto MENU
)

python main.py --preprocess
if errorlevel 1 (
    color 0C
    echo  Preprocessing failed!
    color 0A
    pause
    goto MENU
)

python main.py --train
if errorlevel 1 (
    color 0C
    echo  Training failed!
    color 0A
    pause
    goto MENU
)

python main.py --evaluate
if errorlevel 1 (
    color 0C
    echo  Evaluation failed!
    color 0A
    pause
    goto MENU
)

echo.
echo  ============================================================
echo   Full pipeline completed successfully!
echo   Now launching the dashboard...
echo  ============================================================
echo.
timeout /t 3 >nul
goto DASHBOARD

:: ============================================================
:: OPTION 2 - PREPROCESS ONLY
:: ============================================================
:PREPROCESS
echo.
echo  ============================================================
echo   RUNNING PREPROCESSING
echo  ============================================================
echo.

if not exist "data\training.1600000.processed.noemoticon.csv" (
    color 0C
    echo  ERROR: Dataset not found in data\ folder!
    echo  Please download it from Kaggle first.
    echo  See data\README.md for instructions.
    color 0A
    pause
    goto MENU
)

python main.py --preprocess
echo.
echo  Preprocessing complete!
pause
goto MENU

:: ============================================================
:: OPTION 3 - TRAIN ONLY
:: ============================================================
:TRAIN
echo.
echo  ============================================================
echo   TRAINING THE MODEL
echo   Expected time: 25-35 minutes on RTX 3060 12GB
echo   Watch your GPU usage in Task Manager!
echo  ============================================================
echo.

if not exist "data\processed_data.csv" (
    color 0C
    echo  ERROR: Processed data not found!
    echo  Please run Preprocessing first (Option 2).
    color 0A
    pause
    goto MENU
)

python main.py --train
echo.
echo  Training complete!
pause
goto MENU

:: ============================================================
:: OPTION 4 - EVALUATE ONLY
:: ============================================================
:EVALUATE
echo.
echo  ============================================================
echo   EVALUATING THE MODEL
echo  ============================================================
echo.

if not exist "models\distilbert_sentiment\" (
    color 0C
    echo  ERROR: Trained model not found!
    echo  Please run Training first (Option 3).
    color 0A
    pause
    goto MENU
)

python main.py --evaluate
echo.
echo  Evaluation complete! Check outputs\plots\ for charts.
pause
goto MENU

:: ============================================================
:: OPTION 5 - DASHBOARD
:: ============================================================
:DASHBOARD
echo.
echo  ============================================================
echo   LAUNCHING DASHBOARD
echo   Open your browser at: http://127.0.0.1:8050
echo   Press Ctrl+C in this window to stop the dashboard.
echo  ============================================================
echo.

if not exist "models\distilbert_sentiment\" (
    color 0E
    echo  WARNING: Trained model not found.
    echo  The dashboard will load but Live Prediction tab
    echo  will not work until you train the model.
    echo.
    color 0A
)

:: Open browser automatically after 3 seconds
start /b cmd /c "timeout /t 3 >nul && start http://127.0.0.1:8050"

python app/dashboard.py
pause
goto MENU

:: ============================================================
:: OPTION 6 - DEMO PREDICTIONS
:: ============================================================
:PREDICT
echo.
echo  ============================================================
echo   RUNNING DEMO PREDICTIONS
echo  ============================================================
echo.

if not exist "models\distilbert_sentiment\" (
    color 0C
    echo  ERROR: Trained model not found!
    echo  Please run Training first (Option 3).
    color 0A
    pause
    goto MENU
)

python src/predict.py
echo.
pause
goto MENU

:: ============================================================
:: EXIT
:: ============================================================
:EXIT
echo.
echo  Thank you for using the Social Media Sentiment Analysis Dashboard!
echo  Good luck with your project!
echo.
pause
exit /b 0