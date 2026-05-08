@echo off
echo Setting up RAG Semantic Cache project...

if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate
pip install -r requirements.txt

python run.py setup

echo.
echo Setup complete! Run the following to start the app:
echo   venv\Scripts\activate
echo   python run.py app
pause