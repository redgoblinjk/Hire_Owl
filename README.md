# Resume Processing API with Layout Analysis

A FastAPI backend that processes resume files (PDF, DOCX, TXT, JPG, PNG) with advanced layout analysis using Hugging Face LayoutLMv3. **The API now provides visual structure detection, automatic section classification, and ordered text extraction with metadata.**

## Features

- **LayoutLMv3 Integration**: Advanced visual structure detection using transformer models
- **Automatic Section Classification**: Detects contact, experience, skills, education, and other resume sections
- **Text Ordering**: Ensures correct reading order (left to right, top to bottom)
- **Bounding Box Detection**: Precise positioning of text blocks and sections
- **Enhanced OCR**: Layout-aware OCR processing for better accuracy
- **Always Returns Text**: Extracts text from all supported file types when possible
- **Advanced Image Preprocessing**: OpenCV-based preprocessing (noise reduction, deskewing, thresholding)
- **File Type Detection**: Automatically detects file types using file signatures and extensions
- **Scanned PDF Detection**: Identifies scanned PDFs and applies OCR processing
- **File Size Validation**: 10MB file size limit
- **Graceful Fallback**: Works without advanced features (with reduced functionality)
- **Error Handling**: Comprehensive error handling with meaningful messages

## Supported File Types

- **PDF**: Native text extraction + OCR for scanned PDFs + Layout analysis
- **DOCX**: Direct text extraction + Layout analysis
- **TXT**: Direct text extraction with UTF-8 and Latin-1 encoding support + Layout analysis
- **JPG/PNG/BMP/TIFF**: OCR with layout preprocessing

## Quick Start

1. **Start the server:**
```bash
./start.sh
```

2. **Access the API:**
- API: http://localhost:8000
- Interactive docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

3. **Test with example files:**
```bash
python example_usage.py
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd resume-processing-api
```

2. Create and activate virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. **Optional: Install Tesseract for OCR functionality**
   - **macOS**: `brew install tesseract`
   - **Ubuntu/Debian**: `sudo apt-get install tesseract-ocr`
   - **Windows**: Download from https://github.com/UB-Mannheim/tesseract/wiki

## Usage

### Running the Server

**Option 1: Using the startup script (recommended)**
```bash
./start.sh
```

**Option 2: Manual startup**
```bash
source .venv/bin/activate
python main.py
```

**Option 3: Using uvicorn directly**
```bash
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### API Endpoints

#### POST `/process-resume/`

Upload a resume file for processing with layout analysis. **Always returns extracted text with structure metadata when possible.**

**Request:**
- Content-Type: `multipart/form-data`
- Body: File upload

**Response:**
```json
{
  "filename": "resume.pdf",
  "mime_type": "application/pdf",
  "file_size": 123456,
  "ocr_required": false,
  "raw_text": "Extracted text content...",
  "processed_image": null,
  "tesseract_available": true,
  "layout_parser_available": true,
  "ordered_text": "Text in correct reading order...",
  "sections": [
    {
      "name": "contact",
      "content": "John Doe\njohn.doe@email.com",
      "bbox": [50, 50, 200, 150],
      "confidence": 0.95
    },
    {
      "name": "experience",
      "content": "Senior Developer - Tech Corp...",
      "bbox": [250, 200, 600, 400],
      "confidence": 0.88
    }
  ],
  "text_blocks": [
    {
      "text": "John Doe",
      "bbox": [50, 50, 120, 70],
      "confidence": 0.95,
      "section_type": "contact"
    }
  ],
  "layout_analysis": {
    "total_blocks": 25,
    "detected_sections": 6,
    "avg_confidence": 0.87
  }
}
```

**Response Fields:**
- `filename`: Original filename
- `mime_type`: Detected MIME type
- `file_size`: File size in bytes
- `ocr_required`: Boolean indicating if OCR was used
- `raw_text`: **Always contains extracted text** (when possible)
- `processed_image`: Hex-encoded processed image (for OCR-ready files)
- `tesseract_available`: Boolean indicating if OCR functionality is available
- `layout_parser_available`: Boolean indicating if layout analysis is available
- `ordered_text`: Text in correct reading order
- `sections`: Array of detected sections with metadata
- `text_blocks`: Array of individual text blocks with positioning
- `layout_analysis`: Overall layout analysis metrics

#### GET `/`

Health check endpoint with service availability status.

#### GET `/health`

Health check endpoint with service availability status.

### Example Usage

#### Using curl

```bash
curl -X POST "http://localhost:8000/process-resume/" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@resume.pdf"
```

#### Using Python requests

```python
import requests

url = "http://localhost:8000/process-resume/"
files = {"file": open("resume.pdf", "rb")}

response = requests.post(url, files=files)
result = response.json()

print(f"Layout Parser Available: {result['layout_parser_available']}")
print(f"Detected Sections: {len(result['sections'])}")
print(f"Ordered Text: {result['ordered_text']}")
```

#### Using the provided example script

```bash
python example_usage.py
```

## Layout Analysis

### LayoutLMv3 Processing Pipeline

1. **Image Preprocessing**: Noise reduction, deskewing, thresholding
2. **Text Block Detection**: OCR-based text detection with bounding boxes
3. **Section Classification**: Keyword-based and positional classification
4. **Text Ordering**: Left-to-right, top-to-bottom ordering
5. **Structure Extraction**: Organized sections with metadata

### Section Classification

The system automatically detects and classifies resume sections:

- **Contact**: Email, phone, address, LinkedIn, GitHub
- **Summary**: Summary, objective, profile, about
- **Experience**: Work experience, employment history
- **Education**: Academic background, degrees, universities
- **Skills**: Technical skills, technologies, tools
- **Projects**: Project portfolio, achievements
- **Certifications**: Certificates, awards, recognitions
- **Languages**: Language proficiencies

### Layout Analysis Configuration

- **Model**: LayoutLMv3 transformer with LSTM neural network
- **Text Detection**: Tesseract OCR with layout awareness
- **Section Detection**: Keyword-based + positional heuristics
- **Confidence Scoring**: Per-block and per-section confidence metrics

### Fallback Behavior

When LayoutLMv3 is not available:
- Basic text extraction continues to work
- OCR functionality remains available (if Tesseract installed)
- Simple section detection using basic heuristics
- The API remains fully functional for text-based files

## Testing

Run the comprehensive test script to verify functionality:

```bash
python test_api.py
```

This will test:
- Basic file processing
- Layout analysis functionality
- Section detection and classification
- Text ordering and bounding box detection
- Error handling and fallback behavior

## Error Handling

The API returns appropriate HTTP status codes:

- `200`: Success (always returns text when possible)
- `400`: Bad request (unsupported file type, processing error)
- `413`: File too large
- `500`: Internal server error (including service unavailability)

## Dependencies

- **FastAPI**: Web framework
- **transformers**: Hugging Face transformers for LayoutLMv3
- **torch**: PyTorch for deep learning models
- **pdfplumber**: PDF text extraction
- **python-docx**: DOCX text extraction
- **opencv-python**: Image processing for OCR preparation
- **Pillow**: Image handling
- **pytesseract**: OCR processing interface
- **requests**: HTTP client (for testing)

## Project Structure

```
resume-processing-api/
├── main.py              # FastAPI application with layout analysis
├── layout_parser.py     # LayoutLMv3 parser implementation
├── requirements.txt     # Python dependencies
├── start.sh            # Startup script
├── test_api.py         # Comprehensive test script
├── example_usage.py    # Example usage script
├── INSTALL_TESSERACT.md # Tesseract installation guide
└── README.md           # This file
```

## Performance Considerations

- **Layout Analysis**: Can be slower for complex layouts (first run downloads models)
- **Model Loading**: LayoutLMv3 models are downloaded on first use (~500MB)
- **Memory Usage**: Transformer models require additional memory
- **File Size**: 10MB limit applies to all file types
- **Concurrent Processing**: FastAPI supports async processing for multiple requests

## Troubleshooting

### Layout Analysis Not Working
1. Check if transformers and torch are properly installed
2. Verify internet connection for model downloads
3. Check API health endpoint for layout parser availability
4. First run may take time to download models

### OCR Not Working
1. Check if Tesseract is installed: `tesseract --version`
2. Verify installation path is in system PATH
3. Check API health endpoint for OCR availability status

### Poor Results
1. Ensure images are high quality (300+ DPI)
2. Check image preprocessing results
3. Consider manual image cleanup before upload
4. Complex layouts may require multiple processing attempts

### Performance Issues
1. Reduce image resolution if processing is slow
2. Use smaller file sizes
3. Consider batch processing for multiple files
4. First-time model loading may take several minutes

## License

MIT License 