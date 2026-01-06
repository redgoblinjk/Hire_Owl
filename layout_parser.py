"""
LayoutLMv3-based resume parsing for visual structure detection
"""

import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForSequenceClassification
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import cv2
import tempfile
import os
from dataclasses import dataclass
import json

@dataclass
class TextBlock:
    """Represents a text block with position and content"""
    text: str
    bbox: List[int]  # [x0, y0, x1, y1]
    confidence: float
    section_type: Optional[str] = None
    page: int = 0

@dataclass
class Section:
    """Represents a detected section in the resume"""
    name: str
    content: str
    bbox: List[int]
    confidence: float
    page: int = 0

class LayoutLMv3Parser:
    """LayoutLMv3-based parser for resume structure detection"""
    
    def __init__(self, model_name: str = "microsoft/layoutlmv3-base"):
        """
        Initialize the LayoutLMv3 parser
        
        Args:
            model_name: Hugging Face model name for LayoutLMv3
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = LayoutLMv3Processor.from_pretrained(model_name)
        self.model = LayoutLMv3ForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Common resume section keywords for classification
        self.section_keywords = {
            "contact": ["email", "phone", "address", "linkedin", "github", "website"],
            "summary": ["summary", "objective", "profile", "about"],
            "experience": ["experience", "work", "employment", "career"],
            "education": ["education", "academic", "degree", "university", "college"],
            "skills": ["skills", "technologies", "languages", "tools"],
            "projects": ["projects", "portfolio", "achievements"],
            "certifications": ["certifications", "certificates", "awards"],
            "languages": ["languages", "fluent", "proficient"]
        }
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for better OCR and layout detection"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply noise reduction
        denoised = cv2.fastNlMeansDenoising(gray)
        
        # Apply deskewing
        deskewed = self._deskew_image(denoised)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            deskewed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        return thresh
    
    def _deskew_image(self, image: np.ndarray) -> np.ndarray:
        """Deskew an image to correct rotation"""
        try:
            # Apply threshold to get binary image
            thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            
            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return image
            
            # Find the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Get the minimum area rectangle
            rect = cv2.minAreaRect(largest_contour)
            angle = rect[2]
            
            # Adjust angle
            if angle < -45:
                angle = 90 + angle
            
            # Rotate the image
            if abs(angle) > 0.5:
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                return rotated
            
            return image
        except Exception:
            return image
    
    def detect_text_blocks(self, image: np.ndarray, use_ocr: bool = True) -> List[TextBlock]:
        """
        Detect text blocks in the image using OCR and layout analysis
        
        Args:
            image: Input image as numpy array
            use_ocr: Whether to use OCR for text extraction
            
        Returns:
            List of TextBlock objects
        """
        text_blocks = []
        
        if use_ocr:
            # Use Tesseract OCR for text detection
            try:
                import pytesseract
                
                # Get OCR data with bounding boxes
                ocr_data = pytesseract.image_to_data(
                    image, 
                    output_type=pytesseract.Output.DICT,
                    config='--oem 3 --psm 6'
                )
                
                # Process OCR results
                for i in range(len(ocr_data['text'])):
                    text = ocr_data['text'][i].strip()
                    if text and int(ocr_data['conf'][i]) > 30:  # Filter low confidence
                        bbox = [
                            ocr_data['left'][i],
                            ocr_data['top'][i],
                            ocr_data['left'][i] + ocr_data['width'][i],
                            ocr_data['top'][i] + ocr_data['height'][i]
                        ]
                        confidence = float(ocr_data['conf'][i]) / 100.0
                        
                        text_block = TextBlock(
                            text=text,
                            bbox=bbox,
                            confidence=confidence
                        )
                        text_blocks.append(text_block)
                        
            except ImportError:
                # Fallback to basic text detection
                text_blocks = self._basic_text_detection(image)
        else:
            text_blocks = self._basic_text_detection(image)
        
        return text_blocks
    
    def _basic_text_detection(self, image: np.ndarray) -> List[TextBlock]:
        """Basic text detection using contour analysis"""
        text_blocks = []
        
        # Find contours
        contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Filter small contours
            if cv2.contourArea(contour) > 100:
                x, y, w, h = cv2.boundingRect(contour)
                bbox = [x, y, x + w, y + h]
                
                # Extract text from this region (placeholder)
                text = f"Text block at ({x}, {y})"
                
                text_block = TextBlock(
                    text=text,
                    bbox=bbox,
                    confidence=0.5
                )
                text_blocks.append(text_block)
        
        return text_blocks
    
    def classify_sections(self, text_blocks: List[TextBlock]) -> List[TextBlock]:
        """
        Classify text blocks into resume sections
        
        Args:
            text_blocks: List of detected text blocks
            
        Returns:
            List of TextBlock objects with section classification
        """
        for block in text_blocks:
            text_lower = block.text.lower()
            
            # Classify based on keywords
            for section_name, keywords in self.section_keywords.items():
                if any(keyword in text_lower for keyword in keywords):
                    block.section_type = section_name
                    break
            
            # If no specific section found, try to infer from position
            if not block.section_type:
                block.section_type = self._infer_section_from_position(block, text_blocks)
        
        return text_blocks
    
    def _infer_section_from_position(self, block: TextBlock, all_blocks: List[TextBlock]) -> str:
        """Infer section type based on position and context"""
        # Simple heuristics based on vertical position
        y_position = block.bbox[1]
        
        # Normalize y position (assuming standard resume layout)
        if y_position < 100:
            return "contact"
        elif y_position < 200:
            return "summary"
        elif y_position < 400:
            return "experience"
        else:
            return "education"  # Default fallback
    
    def order_text_blocks(self, text_blocks: List[TextBlock]) -> List[TextBlock]:
        """
        Order text blocks in reading order (left to right, top to bottom)
        
        Args:
            text_blocks: List of text blocks
            
        Returns:
            Ordered list of text blocks
        """
        # Sort by y-coordinate first (top to bottom)
        # Then by x-coordinate within similar y-coordinates (left to right)
        def sort_key(block):
            # Group blocks by vertical position (within 20 pixels)
            y_group = block.bbox[1] // 20
            return (y_group, block.bbox[0])
        
        return sorted(text_blocks, key=sort_key)
    
    def extract_sections(self, text_blocks: List[TextBlock]) -> List[Section]:
        """
        Extract organized sections from text blocks
        
        Args:
            text_blocks: List of classified text blocks
            
        Returns:
            List of Section objects
        """
        sections = {}
        
        for block in text_blocks:
            section_name = block.section_type or "other"
            
            if section_name not in sections:
                sections[section_name] = {
                    'content': [],
                    'bboxes': [],
                    'confidences': []
                }
            
            sections[section_name]['content'].append(block.text)
            sections[section_name]['bboxes'].append(block.bbox)
            sections[section_name]['confidences'].append(block.confidence)
        
        # Convert to Section objects
        result = []
        for section_name, data in sections.items():
            # Calculate overall bounding box
            all_bboxes = data['bboxes']
            overall_bbox = [
                min(bbox[0] for bbox in all_bboxes),
                min(bbox[1] for bbox in all_bboxes),
                max(bbox[2] for bbox in all_bboxes),
                max(bbox[3] for bbox in all_bboxes)
            ]
            
            # Calculate average confidence
            avg_confidence = sum(data['confidences']) / len(data['confidences'])
            
            # Join content
            content = ' '.join(data['content'])
            
            section = Section(
                name=section_name,
                content=content,
                bbox=overall_bbox,
                confidence=avg_confidence
            )
            result.append(section)
        
        return result
    
    def parse_resume_image(self, image: np.ndarray, use_ocr: bool = True) -> Dict[str, Any]:
        """
        Parse a resume image and extract structured information
        
        Args:
            image: Input image as numpy array
            use_ocr: Whether to use OCR for text extraction
            
        Returns:
            Dictionary containing parsed information
        """
        # Preprocess image
        processed_image = self.preprocess_image(image)
        
        # Detect text blocks
        text_blocks = self.detect_text_blocks(processed_image, use_ocr)
        
        # Classify sections
        classified_blocks = self.classify_sections(text_blocks)
        
        # Order text blocks
        ordered_blocks = self.order_text_blocks(classified_blocks)
        
        # Extract sections
        sections = self.extract_sections(ordered_blocks)
        
        # Generate ordered text
        ordered_text = ' '.join([block.text for block in ordered_blocks])
        
        # Prepare result
        result = {
            'ordered_text': ordered_text,
            'sections': [
                {
                    'name': section.name,
                    'content': section.content,
                    'bbox': section.bbox,
                    'confidence': section.confidence
                }
                for section in sections
            ],
            'text_blocks': [
                {
                    'text': block.text,
                    'bbox': block.bbox,
                    'confidence': block.confidence,
                    'section_type': block.section_type
                }
                for block in ordered_blocks
            ],
            'layout_analysis': {
                'total_blocks': len(text_blocks),
                'detected_sections': len(sections),
                'avg_confidence': sum(block.confidence for block in text_blocks) / len(text_blocks) if text_blocks else 0
            }
        }
        
        return result
    
    def parse_resume_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Parse multi-page PDF resume with text extraction first, OCR as fallback"""
        try:
            # First, try to extract text directly from PDF
            text_content = self._extract_text_from_pdf(pdf_path)
            
            if text_content and len(text_content.strip()) > 100:
                # We got good text content, use it directly
                return {
                    'ordered_text': text_content,
                    'sections': [{'name': 'content', 'content': text_content, 'bbox': [0, 0, 100, 100], 'confidence': 1.0}],
                    'text_blocks': [{'text': text_content, 'bbox': [0, 0, 100, 100], 'confidence': 1.0, 'section_type': 'content'}],
                    'layout_analysis': {'total_pages': 1, 'total_blocks': 1, 'detected_sections': 1, 'avg_confidence': 1.0}
                }
            
            # If text extraction failed or returned very little text, fall back to OCR
            print("Text extraction failed, falling back to OCR...")
            return self._parse_pdf_with_ocr(pdf_path)
            
        except Exception as e:
            print(f"Error parsing PDF: {e}")
            return {
                'ordered_text': '',
                'sections': [],
                'text_blocks': [],
                'layout_analysis': {'total_pages': 0, 'total_blocks': 0, 'detected_sections': 0, 'avg_confidence': 0.0}
            }
    
    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using multiple methods"""
        text = ""
        
        # Method 1: Try pdfplumber first
        try:
            import pdfplumber
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            
            if len(text.strip()) > 50:
                return text.strip()
        except Exception as e:
            print(f"pdfplumber failed: {e}")
        
        # Method 2: Try PyPDF2
        try:
            import PyPDF2
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            
            if len(text.strip()) > 50:
                return text.strip()
        except ImportError:
            print("PyPDF2 not available")
        except Exception as e:
            print(f"PyPDF2 failed: {e}")
        
        # Method 3: Try pdfminer.six
        try:
            from pdfminer.high_level import extract_text
            text = extract_text(pdf_path)
            if len(text.strip()) > 50:
                return text.strip()
        except ImportError:
            print("pdfminer.six not available")
        except Exception as e:
            print(f"pdfminer.six failed: {e}")
        
        return text.strip()
    
    def _parse_pdf_with_ocr(self, pdf_path: str) -> Dict[str, Any]:
        """Parse PDF using OCR (fallback method)"""
        try:
            import pdfplumber
            import cv2
            import numpy as np
            
            all_text_blocks = []
            all_sections = []
            total_blocks = 0
            total_confidence = 0.0
            
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    # Convert PDF page to image
                    page_image = page.to_image()
                    if page_image:
                        # Convert PIL image to OpenCV format
                        pil_image = page_image.original
                        opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                        
                        # Parse the image
                        page_result = self.parse_resume_image(opencv_image, use_ocr=True)
                        
                        # Add page number to text blocks
                        for block in page_result.get('text_blocks', []):
                            block['page'] = page_num
                            all_text_blocks.append(block)
                            total_blocks += 1
                            total_confidence += block.get('confidence', 0.0)
                        
                        # Add sections
                        for section in page_result.get('sections', []):
                            section['page'] = page_num
                            all_sections.append(section)
            
            # Combine all text
            ordered_text = '\n'.join([block['text'] for block in all_text_blocks])
            
            # Calculate average confidence
            avg_confidence = total_confidence / total_blocks if total_blocks > 0 else 0.0
            
            return {
                'ordered_text': ordered_text,
                'sections': all_sections,
                'text_blocks': all_text_blocks,
                'layout_analysis': {
                    'total_pages': len(pdf.pages),
                    'total_blocks': total_blocks,
                    'detected_sections': len(all_sections),
                    'avg_confidence': avg_confidence
                }
            }
            
        except Exception as e:
            print(f"OCR parsing failed: {e}")
            return {
                'ordered_text': '',
                'sections': [],
                'text_blocks': [],
                'layout_analysis': {'total_pages': 0, 'total_blocks': 0, 'detected_sections': 0, 'avg_confidence': 0.0}
            } 