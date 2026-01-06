#!/bin/bash

# Resume Processing API Startup Script

echo "🚀 Starting Resume Processing API..."

# Activate virtual environment
source .venv/bin/activate

# Check if virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "❌ Virtual environment not activated. Please check your setup."
    exit 1
fi

echo "✅ Virtual environment activated: $VIRTUAL_ENV"

# Check if all dependencies are installed
echo "📦 Checking dependencies..."
python -c "import fastapi, pdfplumber, docx, cv2, PIL, requests" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Missing dependencies. Installing..."
    pip install -r requirements.txt
fi

echo "✅ Dependencies verified"

# Start the application
echo "🌐 Starting FastAPI server on http://localhost:8000"
echo "📚 API Documentation will be available at:"
echo "   - Swagger UI: http://localhost:8000/docs"
echo "   - ReDoc: http://localhost:8000/redoc"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python main.py 