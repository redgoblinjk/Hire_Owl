#!/usr/bin/env python3
"""
Test script for the Resume Processing API with Layout Analysis & Text Segmentation
"""

import requests
import json
import tempfile
import os
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def create_test_files():
    """Create test files for testing"""
    test_files = {}
    
    # Create a test TXT file with structured sections
    txt_content = """JOHN DOE
Software Engineer
john.doe@email.com | (555) 123-4567
LinkedIn: linkedin.com/in/johndoe

SUMMARY
Experienced software engineer with 5+ years in full-stack development and machine learning.

EXPERIENCE
Senior Developer - Tech Corp (2020-2023)
• Led development of Python applications
• Implemented FastAPI microservices

SKILLS
Python, FastAPI, OpenCV, Machine Learning, SQL, Docker, AWS, Git

EDUCATION
BS Computer Science - University of Technology
GPA: 3.8/4.0

CERTIFICATIONS
AWS Certified Developer Associate
Google Cloud Professional Developer"""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(txt_content)
        test_files['txt'] = f.name
    
    # Create a test DOCX file (simplified)
    from docx import Document
    doc = Document()
    doc.add_paragraph("Jane Smith")
    doc.add_paragraph("Data Scientist")
    doc.add_paragraph("jane.smith@email.com")
    doc.add_paragraph("(555) 987-6543")
    doc.add_paragraph("EXPERIENCE")
    doc.add_paragraph("Data Scientist - AI Corp (2021-2023)")
    doc.add_paragraph("• Developed ML models for prediction")
    doc.add_paragraph("SKILLS")
    doc.add_paragraph("Python, R, TensorFlow, PyTorch, SQL, AWS")
    
    with tempfile.NamedTemporaryFile(suffix='.docx', delete=False) as f:
        doc.save(f.name)
        test_files['docx'] = f.name
    
    # Create a test image with complex layout for layout analysis testing
    try:
        # Create a complex resume layout image
        img = Image.new('RGB', (800, 1000), color='white')
        draw = ImageDraw.Draw(img)
        
        # Try to use a default font, fallback to basic if not available
        try:
            title_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
            header_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 18)
            body_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 14)
        except:
            title_font = ImageFont.load_default()
            header_font = ImageFont.load_default()
            body_font = ImageFont.load_default()
        
        # Header section (top)
        draw.text((50, 50), "JOHN DOE", fill='black', font=title_font)
        draw.text((50, 90), "Software Engineer", fill='black', font=header_font)
        draw.text((50, 120), "john.doe@email.com | (555) 123-4567", fill='black', font=body_font)
        draw.text((50, 145), "LinkedIn: linkedin.com/in/johndoe", fill='black', font=body_font)
        
        # Summary section (left column)
        draw.text((50, 200), "SUMMARY", fill='black', font=header_font)
        draw.text((50, 230), "Experienced software engineer with 5+ years", fill='black', font=body_font)
        draw.text((50, 250), "in full-stack development and machine learning.", fill='black', font=body_font)
        
        # Experience section (right column)
        draw.text((450, 200), "EXPERIENCE", fill='black', font=header_font)
        draw.text((450, 230), "Senior Developer - Tech Corp (2020-2023)", fill='black', font=body_font)
        draw.text((450, 250), "• Led development of Python applications", fill='black', font=body_font)
        draw.text((450, 270), "• Implemented FastAPI microservices", fill='black', font=body_font)
        
        # Skills section (bottom left)
        draw.text((50, 400), "SKILLS", fill='black', font=header_font)
        draw.text((50, 430), "Python, FastAPI, OpenCV, Machine Learning", fill='black', font=body_font)
        draw.text((50, 450), "SQL, Docker, AWS, Git", fill='black', font=body_font)
        
        # Education section (bottom right)
        draw.text((450, 400), "EDUCATION", fill='black', font=header_font)
        draw.text((450, 430), "BS Computer Science", fill='black', font=body_font)
        draw.text((450, 450), "University of Technology", fill='black', font=body_font)
        draw.text((450, 470), "GPA: 3.8/4.0", fill='black', font=body_font)
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img.save(f.name)
            test_files['png'] = f.name
    except Exception as e:
        print(f"Warning: Could not create test image: {e}")
    
    return test_files

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:8000"
    
    # Test health endpoint
    try:
        response = requests.get(f"{base_url}/health")
        print(f"Health check: {response.status_code} - {response.json()}")
    except requests.exceptions.ConnectionError:
        print("❌ Server not running. Start the server with: python main.py")
        return False
    
    # Test root endpoint
    try:
        response = requests.get(f"{base_url}/")
        print(f"Root endpoint: {response.status_code} - {response.json()}")
    except requests.exceptions.ConnectionError:
        print("❌ Server not running. Please start it with: python main.py")
        return False
    
    # Create test files
    test_files = create_test_files()
    
    # Test file processing
    for file_type, file_path in test_files.items():
        try:
            with open(file_path, 'rb') as f:
                files = {'file': (f'test.{file_type}', f, f'application/{file_type}')}
                response = requests.post(f"{base_url}/process-resume/", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"✅ {file_type.upper()} processing successful:")
                    print(f"   MIME type: {result['mime_type']}")
                    print(f"   OCR required: {result['ocr_required']}")
                    print(f"   Tesseract available: {result.get('tesseract_available', 'N/A')}")
                    print(f"   Layout parser available: {result.get('layout_parser_available', 'N/A')}")
                    print(f"   Text segmenter available: {result.get('text_segmenter_available', 'N/A')}")
                    print(f"   Text length: {len(result['raw_text'])} characters")
                    
                    # Check for layout analysis results
                    if 'sections' in result:
                        print(f"   Detected sections: {len(result['sections'])}")
                        for section in result['sections'][:3]:  # Show first 3 sections
                            print(f"     - {section['name']}: {section['content'][:50]}...")
                    
                    if 'layout_analysis' in result:
                        layout = result['layout_analysis']
                        print(f"   Layout analysis: {layout.get('total_blocks', 0)} blocks, {layout.get('detected_sections', 0)} sections")
                    
                    # Check for text segmentation results
                    if result.get('segmentation_available', False):
                        print("   📋 Text segmentation results:")
                        print(f"     - Personal info: {len(result.get('personal_info', ''))} chars")
                        print(f"     - Work experience: {len(result.get('work_experience', ''))} chars")
                        print(f"     - Education: {len(result.get('education', ''))} chars")
                        print(f"     - Skills: {len(result.get('skills', ''))} chars")
                        print(f"     - Certifications: {len(result.get('certifications', ''))} chars")
                        print(f"     - Achievements: {len(result.get('achievements', ''))} chars")
                        
                        # Show contact info
                        if 'contact_info' in result:
                            contact = result['contact_info']
                            print(f"     - Emails: {len(contact.get('emails', []))}")
                            print(f"     - Phones: {len(contact.get('phones', []))}")
                            print(f"     - LinkedIn: {contact.get('linkedin', 'None')}")
                            print(f"     - GitHub: {contact.get('github', 'None')}")
                        
                        # Show dates
                        if 'dates' in result:
                            print(f"     - Dates found: {len(result['dates'])}")
                        
                        # Show entities
                        if 'entities' in result:
                            total_entities = sum(len(entities) for entities in result['entities'].values())
                            print(f"     - Total entities: {total_entities}")
                    
                    if result['ocr_required'] and result.get('tesseract_available'):
                        print(f"   OCR extracted text: {result['raw_text'][:100]}...")
                    elif result['ocr_required'] and not result.get('tesseract_available'):
                        print(f"   OCR required but Tesseract not available: {result['raw_text']}")
                    else:
                        print(f"   Direct text extraction: {result['raw_text'][:100]}...")
                else:
                    print(f"❌ {file_type.upper()} processing failed: {response.status_code}")
                    print(f"   Error: {response.text}")
                    
        except Exception as e:
            print(f"❌ Error testing {file_type}: {str(e)}")
        finally:
            # Clean up test file
            try:
                os.unlink(file_path)
            except:
                pass
    
    return True

def test_text_segmentation():
    """Test text segmentation functionality specifically"""
    base_url = "http://localhost:8000"
    
    print("\n🧪 Testing Text Segmentation functionality...")
    
    # Check if text segmenter is available
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            health_data = response.json()
            if health_data.get('text_segmenter_available'):
                print("✅ spaCy text segmenter is available - Text segmentation enabled")
            else:
                print("⚠️  spaCy text segmenter not available - Text segmentation disabled")
                print("   This is normal if spaCy models are not fully loaded")
                return True
    except:
        print("❌ Could not check text segmenter availability")
        return False
    
    # Create a test text file with structured content
    test_content = """ALICE JOHNSON
Senior Data Scientist
alice.johnson@email.com
(555) 987-6543
linkedin.com/in/alicejohnson
github.com/alicejohnson

SUMMARY
Experienced data scientist with expertise in machine learning and statistical analysis.

EXPERIENCE
Data Scientist - AI Corp (2021-2023)
• Developed ML models for prediction
• Led team of 5 data scientists

Machine Learning Engineer - Tech Inc (2019-2021)
• Built recommendation systems
• Optimized model performance

EDUCATION
MS Computer Science - Stanford University
BS Mathematics - MIT

SKILLS
Python, R, TensorFlow, PyTorch, SQL, AWS, Docker, Git

CERTIFICATIONS
AWS Certified Machine Learning Specialist
Google Cloud Professional Data Engineer

ACHIEVEMENTS
• Published 3 papers in top ML conferences
• Led team that improved model accuracy by 25%
• Won Best Paper Award at ICML 2022"""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(test_content)
        test_file_path = f.name
    
    try:
        # Test text segmentation processing
        with open(test_file_path, 'rb') as f:
            files = {'file': ('segmentation_test.txt', f, 'text/plain')}
            response = requests.post(f"{base_url}/process-resume/", files=files)
            
            if response.status_code == 200:
                result = response.json()
                print("✅ Text segmentation test successful!")
                print(f"   Segmentation available: {result.get('segmentation_available', False)}")
                
                if result.get('segmentation_available', False):
                    print("   📋 Extracted sections:")
                    print(f"     - Personal info: {result.get('personal_info', '')[:50]}...")
                    print(f"     - Work experience: {result.get('work_experience', '')[:50]}...")
                    print(f"     - Education: {result.get('education', '')[:50]}...")
                    print(f"     - Skills: {result.get('skills', '')[:50]}...")
                    print(f"     - Certifications: {result.get('certifications', '')[:50]}...")
                    print(f"     - Achievements: {result.get('achievements', '')[:50]}...")
                    
                    # Show contact info
                    if 'contact_info' in result:
                        contact = result['contact_info']
                        print("   📞 Contact information:")
                        print(f"     - Emails: {contact.get('emails', [])}")
                        print(f"     - Phones: {contact.get('phones', [])}")
                        print(f"     - LinkedIn: {contact.get('linkedin', 'None')}")
                        print(f"     - GitHub: {contact.get('github', 'None')}")
                    
                    # Show dates
                    if 'dates' in result:
                        print(f"   📅 Dates found: {result['dates']}")
                    
                    # Show entities
                    if 'entities' in result:
                        print("   🏷️  Extracted entities:")
                        for section, entities in result['entities'].items():
                            if entities:
                                print(f"     - {section}: {len(entities)} entities")
                                for entity in entities[:3]:  # Show first 3 entities
                                    print(f"       • {entity['type']}: {entity['value']}")
                    
                    # Show segmentation stats
                    if 'segmentation_stats' in result:
                        stats = result['segmentation_stats']
                        print("   📊 Segmentation statistics:")
                        print(f"     - Sections with content: {stats.get('sections_with_content', 0)}")
                        print(f"     - Total entities: {stats.get('total_entities', 0)}")
                        print(f"     - Confidence: {stats.get('segmentation_confidence', 0):.2f}")
                else:
                    print(f"   ❌ Segmentation failed: {result.get('message', 'Unknown error')}")
            else:
                print(f"❌ Text segmentation test failed: {response.status_code}")
                print(f"   Error: {response.text}")
        
        os.unlink(test_file_path)
        
    except Exception as e:
        print(f"❌ Error in text segmentation test: {str(e)}")
        try:
            os.unlink(test_file_path)
        except:
            pass
    
    return True

def test_layout_analysis():
    """Test layout analysis functionality specifically"""
    base_url = "http://localhost:8000"
    
    print("\n🧪 Testing Layout Analysis functionality...")
    
    # Check if layout parser is available
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            health_data = response.json()
            if health_data.get('layout_parser_available'):
                print("✅ LayoutLMv3 parser is available - Layout analysis enabled")
            else:
                print("⚠️  LayoutLMv3 parser not available - Layout analysis disabled")
                print("   This is normal if transformers/torch are not fully loaded")
                return True
    except:
        print("❌ Could not check layout parser availability")
        return False
    
    # Create a complex test image for layout analysis
    try:
        img = Image.new('RGB', (1000, 1200), color='white')
        draw = ImageDraw.Draw(img)
        
        try:
            title_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 28)
            header_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 20)
            body_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 16)
        except:
            title_font = ImageFont.load_default()
            header_font = ImageFont.load_default()
            body_font = ImageFont.load_default()
        
        # Complex two-column layout
        # Left column
        draw.text((50, 50), "ALICE JOHNSON", fill='black', font=title_font)
        draw.text((50, 90), "Senior Data Scientist", fill='black', font=header_font)
        draw.text((50, 120), "alice.johnson@email.com", fill='black', font=body_font)
        draw.text((50, 145), "(555) 987-6543", fill='black', font=body_font)
        
        draw.text((50, 200), "SUMMARY", fill='black', font=header_font)
        draw.text((50, 230), "Experienced data scientist with expertise", fill='black', font=body_font)
        draw.text((50, 250), "in machine learning and statistical analysis.", fill='black', font=body_font)
        
        draw.text((50, 300), "SKILLS", fill='black', font=header_font)
        draw.text((50, 330), "Python, R, TensorFlow, PyTorch", fill='black', font=body_font)
        draw.text((50, 350), "SQL, AWS, Docker, Git", fill='black', font=body_font)
        
        # Right column
        draw.text((550, 50), "EXPERIENCE", fill='black', font=header_font)
        draw.text((550, 80), "Data Scientist - AI Corp (2021-2023)", fill='black', font=body_font)
        draw.text((550, 100), "• Developed ML models for prediction", fill='black', font=body_font)
        draw.text((550, 120), "• Led team of 5 data scientists", fill='black', font=body_font)
        
        draw.text((550, 180), "Machine Learning Engineer - Tech Inc (2019-2021)", fill='black', font=body_font)
        draw.text((550, 200), "• Built recommendation systems", fill='black', font=body_font)
        draw.text((550, 220), "• Optimized model performance", fill='black', font=body_font)
        
        draw.text((550, 280), "EDUCATION", fill='black', font=header_font)
        draw.text((550, 310), "MS Computer Science - Stanford University", fill='black', font=body_font)
        draw.text((550, 330), "BS Mathematics - MIT", fill='black', font=body_font)
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img.save(f.name)
            
            # Test layout analysis processing
            with open(f.name, 'rb') as img_file:
                files = {'file': ('layout_test.png', img_file, 'image/png')}
                response = requests.post(f"{base_url}/process-resume/", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    print("✅ Layout analysis test successful!")
                    print(f"   Layout parser available: {result.get('layout_parser_available', False)}")
                    print(f"   Detected sections: {len(result.get('sections', []))}")
                    print(f"   Text blocks: {len(result.get('text_blocks', []))}")
                    
                    # Show section details
                    for section in result.get('sections', []):
                        print(f"   Section '{section['name']}': {section['content'][:80]}...")
                    
                    # Show layout analysis metrics
                    if 'layout_analysis' in result:
                        layout = result['layout_analysis']
                        print(f"   Layout metrics: {layout.get('total_blocks', 0)} blocks, {layout.get('detected_sections', 0)} sections, {layout.get('avg_confidence', 0):.2f} avg confidence")
                    
                    # Show text segmentation results
                    if result.get('segmentation_available', False):
                        print("   📋 Text segmentation applied to layout-extracted text:")
                        print(f"     - Personal info: {len(result.get('personal_info', ''))} chars")
                        print(f"     - Work experience: {len(result.get('work_experience', ''))} chars")
                        print(f"     - Skills: {len(result.get('skills', ''))} chars")
                else:
                    print(f"❌ Layout analysis test failed: {response.status_code}")
                    print(f"   Error: {response.text}")
            
            os.unlink(f.name)
            
    except Exception as e:
        print(f"❌ Error in layout analysis test: {str(e)}")
    
    return True

if __name__ == "__main__":
    print("🧪 Testing Resume Processing API with Layout Analysis & Text Segmentation...")
    print("=" * 80)
    
    success = test_api()
    
    if success:
        test_text_segmentation()
        test_layout_analysis()
        print("\n✅ All tests completed!")
        print("\nTo test with real files:")
        print("1. Start the server: python main.py")
        print("2. Visit: http://localhost:8000/docs")
        print("3. Use the interactive API documentation to upload files")
        print("\n💡 Enhanced Features:")
        print("- ✅ LayoutLMv3-based visual structure detection")
        print("- ✅ spaCy-based text segmentation and entity extraction")
        print("- ✅ Automatic section classification (personal_info, work_experience, etc.)")
        print("- ✅ Regex-based entity extraction (emails, phones, dates, URLs)")
        print("- ✅ Contact information extraction (LinkedIn, GitHub)")
        print("- ✅ Text ordering (left to right, top to bottom)")
        print("- ✅ Bounding box detection for text blocks")
        print("- ✅ Enhanced OCR with layout awareness")
        print("- ✅ Confidence scoring for all detected elements")
        print("- ✅ Graceful fallback when advanced features unavailable")
    else:
        print("\n❌ Tests failed. Please check the server status.") 