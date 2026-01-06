#!/usr/bin/env python3
"""
Example usage of the Resume Processing API with Layout Analysis & Text Segmentation
"""

import requests
import json
from pathlib import Path

def process_resume_file(file_path: str, api_url: str = "http://localhost:8000"):
    """
    Process a resume file using the API with layout analysis and text segmentation support
    
    Args:
        file_path: Path to the resume file
        api_url: Base URL of the API
    """
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        return None
    
    try:
        with open(file_path, 'rb') as f:
            files = {'file': (Path(file_path).name, f, 'application/octet-stream')}
            response = requests.post(f"{api_url}/process-resume/", files=files)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Successfully processed: {file_path}")
            print(f"📄 File type: {result['mime_type']}")
            print(f"📏 File size: {result['file_size']} bytes")
            print(f"🔍 OCR required: {result['ocr_required']}")
            print(f"🤖 Tesseract available: {result.get('tesseract_available', 'N/A')}")
            print(f"🏗️  Layout parser available: {result.get('layout_parser_available', 'N/A')}")
            print(f"📋 Text segmenter available: {result.get('text_segmenter_available', 'N/A')}")
            
            # Display layout analysis results
            if result.get('layout_parser_available'):
                print("🏗️  Layout analysis applied successfully")
                if 'sections' in result:
                    print(f"📋 Detected {len(result['sections'])} sections:")
                    for section in result['sections'][:3]:  # Show first 3 sections
                        print(f"   • {section['name'].upper()}: {section['content'][:50]}...")
                
                if 'layout_analysis' in result:
                    layout = result['layout_analysis']
                    print(f"📊 Layout metrics: {layout.get('total_blocks', 0)} text blocks, {layout.get('detected_sections', 0)} sections, {layout.get('avg_confidence', 0):.2f} avg confidence")
            else:
                print("⚠️  Layout analysis not available, using basic processing")
            
            # Display text segmentation results
            if result.get('segmentation_available'):
                print("📋 Text segmentation applied successfully")
                print("📄 Extracted sections:")
                print(f"   • Personal Info: {len(result.get('personal_info', ''))} characters")
                print(f"   • Work Experience: {len(result.get('work_experience', ''))} characters")
                print(f"   • Education: {len(result.get('education', ''))} characters")
                print(f"   • Skills: {len(result.get('skills', ''))} characters")
                print(f"   • Certifications: {len(result.get('certifications', ''))} characters")
                print(f"   • Achievements: {len(result.get('achievements', ''))} characters")
                print(f"   • Summary: {len(result.get('summary', ''))} characters")
                
                # Show contact information
                if 'contact_info' in result:
                    contact = result['contact_info']
                    print("📞 Contact Information:")
                    if contact.get('emails'):
                        print(f"   • Emails: {', '.join(contact['emails'])}")
                    if contact.get('phones'):
                        print(f"   • Phones: {', '.join(contact['phones'])}")
                    if contact.get('linkedin'):
                        print(f"   • LinkedIn: {contact['linkedin']}")
                    if contact.get('github'):
                        print(f"   • GitHub: {contact['github']}")
                    if contact.get('urls'):
                        print(f"   • URLs: {', '.join(contact['urls'][:3])}...")
                
                # Show dates
                if 'dates' in result and result['dates']:
                    print(f"📅 Dates found: {', '.join(result['dates'][:5])}...")
                
                # Show entities
                if 'entities' in result:
                    total_entities = sum(len(entities) for entities in result['entities'].values())
                    print(f"🏷️  Total entities extracted: {total_entities}")
                    
                    # Show entity types
                    entity_types = {}
                    for section_entities in result['entities'].values():
                        for entity in section_entities:
                            entity_type = entity['type']
                            if entity_type not in entity_types:
                                entity_types[entity_type] = 0
                            entity_types[entity_type] += 1
                    
                    if entity_types:
                        print("   Entity types:")
                        for entity_type, count in sorted(entity_types.items(), key=lambda x: x[1], reverse=True)[:5]:
                            print(f"     • {entity_type}: {count}")
                
                # Show segmentation statistics
                if 'segmentation_stats' in result:
                    stats = result['segmentation_stats']
                    print(f"📊 Segmentation confidence: {stats.get('segmentation_confidence', 0):.2f}")
                    print(f"📊 Sections with content: {stats.get('sections_with_content', 0)}")
            else:
                print("⚠️  Text segmentation not available, using basic processing")
            
            if result['ocr_required']:
                if result.get('tesseract_available'):
                    print("📸 OCR processing applied successfully")
                    if result['processed_image']:
                        print("🖼️  Processed image available for OCR")
                else:
                    print("⚠️  OCR required but Tesseract not available")
                    print("   Install Tesseract: brew install tesseract (macOS) or apt-get install tesseract-ocr (Ubuntu)")
            else:
                print("📝 Direct text extraction applied")
            
            print(f"📝 Extracted text ({len(result['raw_text'])} characters):")
            print("-" * 50)
            print(result['raw_text'][:500] + ("..." if len(result['raw_text']) > 500 else ""))
            print("-" * 50)
            
            return result
        else:
            print(f"❌ Error processing {file_path}: {response.status_code}")
            print(f"Error details: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Exception while processing {file_path}: {str(e)}")
        return None

def check_services_status(api_url: str = "http://localhost:8000"):
    """Check the status of all available services"""
    try:
        response = requests.get(f"{api_url}/health")
        if response.status_code == 200:
            health_data = response.json()
            
            print("🔧 Service Status:")
            print(f"   • OCR (Tesseract): {'✅ Available' if health_data.get('ocr_available') else '❌ Not Available'}")
            print(f"   • Layout Analysis (LayoutLMv3): {'✅ Available' if health_data.get('layout_parser_available') else '❌ Not Available'}")
            print(f"   • Text Segmentation (spaCy): {'✅ Available' if health_data.get('text_segmenter_available') else '❌ Not Available'}")
            
            if not health_data.get('ocr_available'):
                print("   💡 To enable OCR: Install Tesseract (see INSTALL_TESSERACT.md)")
            
            if not health_data.get('layout_parser_available'):
                print("   💡 Layout analysis may take time to initialize (downloading models)")
            
            if not health_data.get('text_segmenter_available'):
                print("   💡 Text segmentation may take time to initialize (downloading spaCy models)")
            
            return health_data
        else:
            print(f"❌ Could not check service status: {response.status_code}")
            return None
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to server")
        return None

def demonstrate_text_segmentation(api_url: str = "http://localhost:8000"):
    """Demonstrate text segmentation capabilities"""
    print("\n📋 Text Segmentation Demonstration")
    print("=" * 50)
    
    # Check if text segmentation is available
    health_data = check_services_status(api_url)
    if not health_data or not health_data.get('text_segmenter_available'):
        print("⚠️  Text segmentation not available for demonstration")
        return
    
    print("\n📋 Text Segmentation Features:")
    print("• Automatic section detection and classification")
    print("• Entity extraction using spaCy NLP")
    print("• Regex-based contact information extraction")
    print("• Date detection and parsing")
    print("• URL and social media link extraction")
    print("• Confidence scoring for all extractions")
    print("• Structured JSON output with raw text content")
    
    print("\n📄 Supported Sections:")
    print("• personal_info - Contact details, name, location")
    print("• work_experience - Job history, positions, companies")
    print("• education - Academic background, degrees, institutions")
    print("• skills - Technical skills, technologies, tools")
    print("• certifications - Professional certifications, awards")
    print("• achievements - Accomplishments, projects, publications")
    print("• summary - Professional summary, objective")
    
    print("\n🏷️  Entity Types Extracted:")
    print("• emails - Email addresses")
    print("• phones - Phone numbers")
    print("• dates - Various date formats")
    print("• urls - Web URLs and links")
    print("• linkedin - LinkedIn profile URLs")
    print("• github - GitHub profile URLs")
    print("• person - Person names (via spaCy)")
    print("• org - Organization names (via spaCy)")
    print("• gpe - Geographic locations (via spaCy)")
    
    print("\n💡 Upload a resume to see these features in action!")

def demonstrate_layout_analysis(api_url: str = "http://localhost:8000"):
    """Demonstrate layout analysis capabilities"""
    print("\n🏗️  Layout Analysis Demonstration")
    print("=" * 50)
    
    # Check if layout analysis is available
    health_data = check_services_status(api_url)
    if not health_data or not health_data.get('layout_parser_available'):
        print("⚠️  Layout analysis not available for demonstration")
        return
    
    print("\n🏗️  Layout Analysis Features:")
    print("• Visual structure detection (columns, tables, sections)")
    print("• Automatic section classification (contact, experience, skills, etc.)")
    print("• Text ordering (left to right, top to bottom)")
    print("• Bounding box detection for text blocks")
    print("• Enhanced OCR with layout awareness")
    print("• Confidence scoring for detected elements")
    print("• Multi-page document support")
    
    print("\n💡 Upload a resume with complex layout to see these features in action!")

def main():
    """Main function with example usage"""
    print("📋 Resume Processing API with Layout Analysis & Text Segmentation - Example Usage")
    print("=" * 80)
    
    # Example file paths (you'll need to provide your own files)
    example_files = [
        "resume.txt",
        "resume.docx", 
        "resume.pdf",
        "resume.jpg",
        "resume.png"
    ]
    
    print("To test the API with your files:")
    print("1. Start the server: ./start.sh")
    print("2. Place your resume files in the current directory")
    print("3. Run this script: python example_usage.py")
    print("")
    
    # Check if server is running and service status
    try:
        response = requests.get("http://localhost:8000/health")
        if response.status_code == 200:
            print("✅ Server is running!")
            check_services_status()
        else:
            print("❌ Server responded with error")
            return
    except requests.exceptions.ConnectionError:
        print("❌ Server not running. Please start it with: ./start.sh")
        return
    
    # Demonstrate features
    demonstrate_text_segmentation()
    demonstrate_layout_analysis()
    
    # Process example files if they exist
    for file_path in example_files:
        if Path(file_path).exists():
            print(f"\n🔄 Processing {file_path}...")
            process_resume_file(file_path)
        else:
            print(f"⏭️  Skipping {file_path} (file not found)")
    
    print("\n" + "=" * 80)
    print("💡 Enhanced Features:")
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
    print("")
    print("📋 Supported Formats:")
    print("- PDF: Native text extraction + OCR for scanned PDFs + Layout analysis + Text segmentation")
    print("- DOCX: Direct text extraction + Layout analysis + Text segmentation")
    print("- TXT: Direct text extraction + Layout analysis + Text segmentation")
    print("- Images (JPG/PNG/BMP/TIFF): OCR with layout preprocessing + Text segmentation")
    print("")
    print("🔧 Technical Details:")
    print("- Maximum file size: 10MB")
    print("- Layout analysis: LayoutLMv3 transformer model")
    print("- Text segmentation: spaCy NLP with custom entity extraction")
    print("- Image preprocessing: Noise reduction, deskewing, thresholding")
    print("- OCR engine: Tesseract (when available)")
    print("- Section detection: Keyword-based + positional heuristics")
    print("- Entity extraction: Regex patterns + spaCy named entity recognition")
    print("- API documentation: http://localhost:8000/docs")

if __name__ == "__main__":
    main() 