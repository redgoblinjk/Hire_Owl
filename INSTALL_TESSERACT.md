# Installing Tesseract OCR

This guide will help you install Tesseract OCR to enable full OCR functionality in the Resume Processing API.

## Why Install Tesseract?

Tesseract enables the API to:
- Extract text from images (JPG, PNG, BMP, TIFF)
- Process scanned PDFs
- Provide always-available text extraction from all file types

Without Tesseract, the API will still work for native PDFs, DOCX, and TXT files, but images and scanned PDFs will only return a message indicating OCR is required.

## Installation by Platform

### macOS

**Option 1: Using Homebrew (Recommended)**
```bash
# Install Homebrew if you don't have it
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Tesseract


# Verify installation
tesseract --version
```

**Option 2: Using MacPorts**
```bash
sudo port install tesseract
```

### Ubuntu/Debian

```bash
# Update package list
sudo apt update

# Install Tesseract
sudo apt install tesseract-ocr

# Install additional language packs (optional)
sudo apt install tesseract-ocr-eng tesseract-ocr-fra tesseract-ocr-deu

# Verify installation
tesseract --version
```

### CentOS/RHEL/Fedora

```bash
# CentOS/RHEL
sudo yum install tesseract

# Fedora
sudo dnf install tesseract

# Verify installation
tesseract --version
```

### Windows

1. **Download the installer** from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
2. **Run the installer** and follow the setup wizard
3. **Add to PATH**: The installer should automatically add Tesseract to your system PATH
4. **Verify installation**: Open Command Prompt and run `tesseract --version`

### Using Docker

If you prefer to use Docker, you can run the API in a container with Tesseract pre-installed:

```dockerfile
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Run the application
CMD ["python", "main.py"]
```

## Verifying Installation

After installation, verify that Tesseract is working:

```bash
# Check version
tesseract --version

# Test OCR on a simple image (if you have one)
tesseract test_image.png stdout
```

## Testing with the API

Once Tesseract is installed, restart the API server and check the health endpoint:

```bash
# Start the server
./start.sh

# Check health (in another terminal)
curl http://localhost:8000/health
```

You should see:
```json
{
  "status": "healthy",
  "ocr_available": true
}
```

## Troubleshooting

### Tesseract Not Found

If you get a "Tesseract not found" error:

1. **Check if Tesseract is installed**:
   ```bash
   which tesseract
   tesseract --version
   ```

2. **Check PATH**:
   ```bash
   echo $PATH
   ```

3. **Restart your terminal** after installation to refresh PATH

4. **Restart the API server** after installing Tesseract

### Permission Issues

On Linux/macOS, you might need to use `sudo` for installation:
```bash
sudo apt install tesseract-ocr  # Ubuntu
sudo brew install tesseract     # macOS (if needed)
```

### Language Support

By default, Tesseract includes English. For other languages:

```bash
# Ubuntu/Debian
sudo apt install tesseract-ocr-fra  # French
sudo apt install tesseract-ocr-deu  # German
sudo apt install tesseract-ocr-spa  # Spanish

# macOS
brew install tesseract-lang  # All languages
```

## Performance Tips

- **Image Quality**: Higher resolution images (300+ DPI) produce better OCR results
- **Image Preprocessing**: The API automatically applies preprocessing for better results
- **File Size**: Larger images take longer to process
- **Language**: Specify the correct language for better accuracy

## Next Steps

After installing Tesseract:

1. Restart the API server: `./start.sh`
2. Test with an image file: `python example_usage.py`
3. Check the interactive docs: http://localhost:8000/docs
4. Upload an image or scanned PDF to test OCR functionality

The API will now provide full OCR capabilities and always return extracted text from all supported file types! 