"""
Text segmentation using spaCy for resume parsing
"""

import spacy
import re
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import regex as regex_lib

@dataclass
class ExtractedEntity:
    """Represents an extracted entity with its type and value"""
    entity_type: str
    value: str
    start_pos: int
    end_pos: int
    confidence: float = 1.0

@dataclass
class ResumeSection:
    """Represents a section of the resume"""
    section_type: str
    content: str
    entities: List[ExtractedEntity]
    confidence: float = 1.0

class TextSegmenter:
    """Text segmentation using spaCy for resume parsing"""
    
    def __init__(self):
        """Initialize the text segmenter with spaCy model"""
        try:
            self.nlp = spacy.load("en_core_web_sm")
            self.spacy_available = True
        except OSError:
            print("Warning: spaCy model not available. Using basic segmentation.")
            self.nlp = None
            self.spacy_available = False
        
        # Define section keywords for classification
        self.section_keywords = {
            "personal_info": [
                "name", "email", "phone", "address", "location", "linkedin", 
                "github", "website", "portfolio", "contact", "profile"
            ],
            "summary": [
                "summary", "objective", "profile", "overview", "introduction",
                "about", "professional summary", "career objective"
            ],
            "work_experience": [
                "experience", "work", "employment", "career", "job", "position",
                "senior", "junior", "lead", "manager", "developer", "engineer",
                "analyst", "consultant", "specialist", "coordinator", "work history",
                "professional experience", "employment history"
            ],
            "education": [
                "education", "academic", "degree", "university", "college", 
                "school", "bachelor", "master", "phd", "diploma", "certificate",
                "gpa", "graduation", "major", "minor", "coursework", "academic background"
            ],
            "skills": [
                "skills", "technologies", "languages", "tools", "frameworks",
                "programming", "software", "platforms", "databases", "cloud",
                "methodologies", "certifications", "competencies", "technical skills",
                "programming languages", "technologies", "tools & technologies"
            ],
            "certifications": [
                "certifications", "certificates", "awards", "achievements",
                "recognition", "accreditation", "license", "credential", "certified"
            ],
            "achievements": [
                "achievements", "accomplishments", "awards", "recognition",
                "honors", "publications", "patents", "projects", "portfolio",
                "highlights", "key achievements"
            ]
        }
        
        # Regex patterns for entity extraction
        self.regex_patterns = {
            "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "phone": r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\(\d{3}\)\s*\d{3}[-.\s]?\d{4}\b|\b\+\d{1,3}[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\d{10}\b|\b\(\d{3}\)\s*\d{3}[-.\s]?\d{4}\b',
            "date": r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b|\b\d{4}\b',
            "url": r'https?://(?:[-\w.])+(?:[:\d]+)?(?:/(?:[\w/_.])*(?:\?(?:[\w&=%.])*)?(?:#(?:[\w.])*)?)?',
            "linkedin": r'linkedin\.com/in/[\w-]+',
            "github": r'github\.com/[\w-]+'
        }
    
    def extract_entities_with_regex(self, text: str) -> List[ExtractedEntity]:
        """Extract entities using regex patterns"""
        entities = []
        
        for entity_type, pattern in self.regex_patterns.items():
            matches = regex_lib.finditer(pattern, text, regex_lib.IGNORECASE)
            for match in matches:
                entity = ExtractedEntity(
                    entity_type=entity_type,
                    value=match.group(),
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=1.0
                )
                entities.append(entity)
        
        return entities
    
    def extract_entities_with_spacy(self, text: str) -> List[ExtractedEntity]:
        """Extract entities using spaCy NER"""
        if not self.spacy_available or not self.nlp:
            return []
        
        entities = []
        doc = self.nlp(text)
        
        for ent in doc.ents:
            entity = ExtractedEntity(
                entity_type=ent.label_.lower(),
                value=ent.text,
                start_pos=ent.start_char,
                end_pos=ent.end_char,
                confidence=0.8
            )
            entities.append(entity)
        
        return entities
    
    def classify_section(self, text: str) -> str:
        """Classify text into resume sections based on keywords"""
        text_lower = text.lower().strip()
        
        # Check for exact section headers first
        if any(keyword in text_lower for keyword in ["summary", "objective", "profile"]):
            return "summary"
        elif any(keyword in text_lower for keyword in ["experience", "work", "employment"]):
            return "work_experience"
        elif any(keyword in text_lower for keyword in ["education", "academic", "degree"]):
            return "education"
        elif any(keyword in text_lower for keyword in ["skills", "technologies", "programming"]):
            return "skills"
        elif any(keyword in text_lower for keyword in ["certifications", "certificates", "awards"]):
            return "certifications"
        elif any(keyword in text_lower for keyword in ["achievements", "accomplishments", "highlights"]):
            return "achievements"
        
        # Check for personal info patterns
        if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text):
            return "personal_info"
        
        # Fallback classification
        return self._fallback_classification(text)
    
    def _fallback_classification(self, text: str) -> str:
        """Fallback classification based on content analysis"""
        text_lower = text.lower()
        
        # Count keywords for each section
        scores = {}
        for section, keywords in self.section_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            scores[section] = score
        
        # Return the section with the highest score
        if scores:
            return max(scores, key=scores.get)
        
        return "other"
    
    def split_into_sections(self, text: str) -> List[Tuple[str, str]]:
        """Split text into sections based on headers"""
        lines = text.split('\n')
        sections = []
        current_section = ""
        current_header = "other"
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if this line is a section header
            line_lower = line.lower()
            is_header = False
            
            # Common section headers
            header_patterns = [
                r'^(summary|objective|profile|overview|introduction|about)',
                r'^(experience|work|employment|career|job history|work history)',
                r'^(education|academic|degree|university|college)',
                r'^(skills|technologies|languages|tools|programming)',
                r'^(certifications|certificates|awards|recognition)',
                r'^(achievements|accomplishments|highlights|awards)',
                r'^(projects|portfolio|publications)'
            ]
            
            for pattern in header_patterns:
                if re.match(pattern, line_lower):
                    # Save previous section
                    if current_section.strip():
                        sections.append((current_header, current_section.strip()))
                    
                    # Start new section
                    current_header = self.classify_section(line)
                    current_section = line + "\n"
                    is_header = True
                    break
            
            if not is_header:
                current_section += line + "\n"
        
        # Add the last section
        if current_section.strip():
            sections.append((current_header, current_section.strip()))
        
        # If no sections were found, try to split by common patterns
        if not sections:
            return self._split_by_patterns(text)
        
        return sections
    
    def _split_by_patterns(self, text: str) -> List[Tuple[str, str]]:
        """Split text by common resume patterns when no clear headers are found"""
        sections = []
        
        # Split by double newlines or common separators
        parts = re.split(r'\n\s*\n', text)
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            
            section_type = self.classify_section(part)
            sections.append((section_type, part))
        
        return sections
    
    def _normalize_header(self, header: str) -> str:
        """Normalize section headers"""
        header_lower = header.lower().strip()
        
        # Remove common prefixes/suffixes
        header_lower = re.sub(r'^[0-9]+\.?\s*', '', header_lower)
        header_lower = re.sub(r'[:\-–—]+$', '', header_lower)
        
        return header_lower
    
    def segment_resume(self, text: str) -> Dict[str, Any]:
        """Main method to segment resume text into sections"""
        if not text or not text.strip():
            return {
                "personal_info": "",
                "summary": "",
                "work_experience": "",
                "education": "",
                "skills": "",
                "certifications": "",
                "achievements": "",
                "entities": {}
            }
        
        # Split text into sections
        sections = self.split_into_sections(text)
        
        # Initialize result sections
        result_sections = {
            "personal_info": "",
            "summary": "",
            "work_experience": "",
            "education": "",
            "skills": "",
            "certifications": "",
            "achievements": ""
        }
        
        # Process each section
        for section_type, content in sections:
            if section_type in result_sections:
                if result_sections[section_type]:
                    result_sections[section_type] += "\n\n" + content
                else:
                    result_sections[section_type] = content
        
        # Extract entities for each section
        entities = {}
        for section_name, section_content in result_sections.items():
            if section_content:
                # Extract entities using both regex and spaCy
                regex_entities = self.extract_entities_with_regex(section_content)
                spacy_entities = self.extract_entities_with_spacy(section_content)
                
                # Combine entities (avoid duplicates)
                all_entities = regex_entities + spacy_entities
                entities[section_name] = all_entities
        
        # Add global entities
        global_entities = self.extract_entities_with_regex(text) + self.extract_entities_with_spacy(text)
        entities["global"] = global_entities
        
        return {
            **result_sections,
            "entities": entities
        }
    
    def extract_contact_info(self, text: str) -> Dict[str, Any]:
        """Extract contact information from text"""
        contact_info = {
            "emails": [],
            "phones": [],
            "urls": [],
            "linkedin": None,
            "github": None
        }
        
        # Extract emails
        email_pattern = self.regex_patterns["email"]
        email_matches = re.finditer(email_pattern, text, re.IGNORECASE)
        contact_info["emails"] = list(set([match.group() for match in email_matches]))
        
        # Extract phones with multiple patterns
        phones = []
        
        # Pattern 1: 123-456-7890 or 123.456.7890 or 123 456 7890
        pattern1 = r'\d{3}[-.\s]?\d{3}[-.\s]?\d{4}'
        matches1 = re.finditer(pattern1, text)
        phones.extend([match.group() for match in matches1])
        
        # Pattern 2: (123) 456-7890 or (123)456-7890
        pattern2 = r'\(\d{3}\)\s*\d{3}[-.\s]?\d{4}'
        matches2 = re.finditer(pattern2, text)
        phones.extend([match.group() for match in matches2])
        
        # Pattern 3: +1-123-456-7890
        pattern3 = r'\+\d{1,3}[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}'
        matches3 = re.finditer(pattern3, text)
        phones.extend([match.group() for match in matches3])
        
        # Pattern 4: 1234567890 (10 digits)
        pattern4 = r'\b\d{10}\b'
        matches4 = re.finditer(pattern4, text)
        phones.extend([match.group() for match in matches4])
        
        contact_info["phones"] = list(set(phones))
        
        # Extract URLs
        url_pattern = self.regex_patterns["url"]
        url_matches = re.finditer(url_pattern, text, re.IGNORECASE)
        contact_info["urls"] = list(set([match.group() for match in url_matches]))
        
        # Extract LinkedIn
        linkedin_pattern = self.regex_patterns["linkedin"]
        linkedin_matches = re.finditer(linkedin_pattern, text, re.IGNORECASE)
        linkedin_list = [match.group() for match in linkedin_matches]
        if linkedin_list:
            contact_info["linkedin"] = linkedin_list[0]
        
        # Extract GitHub
        github_pattern = self.regex_patterns["github"]
        github_matches = re.finditer(github_pattern, text, re.IGNORECASE)
        github_list = [match.group() for match in github_matches]
        if github_list:
            contact_info["github"] = github_list[0]
        
        return contact_info
    
    def extract_dates(self, text: str) -> List[str]:
        """Extract dates from text"""
        date_pattern = self.regex_patterns["date"]
        dates = re.findall(date_pattern, text, re.IGNORECASE)
        return list(set(dates))
    
    def get_segmentation_stats(self, text: str) -> Dict[str, Any]:
        """Get statistics about the segmentation"""
        if not text:
            return {
                "total_sections": 0,
                "sections_with_content": 0,
                "total_entities": 0,
                "entity_types": {},
                "section_lengths": {},
                "segmentation_confidence": 0.0
            }
        
        # Segment the text
        segmented = self.segment_resume(text)
        
        # Count sections with content
        sections_with_content = sum(1 for content in segmented.values() if content and content.strip())
        
        # Count entities
        total_entities = 0
        entity_types = {}
        for section_entities in segmented.get("entities", {}).values():
            if isinstance(section_entities, list):
                total_entities += len(section_entities)
                for entity in section_entities:
                    if hasattr(entity, 'entity_type'):
                        entity_types[entity.entity_type] = entity_types.get(entity.entity_type, 0) + 1
        
        # Calculate section lengths
        section_lengths = {}
        for section_name, content in segmented.items():
            if section_name != "entities" and content:
                section_lengths[section_name] = len(content)
        
        # Calculate confidence (simple heuristic)
        confidence = min(1.0, sections_with_content / 3.0)  # At least 3 sections for good confidence
        
        return {
            "total_sections": len(self.section_keywords),
            "sections_with_content": sections_with_content,
            "total_entities": total_entities,
            "entity_types": entity_types,
            "section_lengths": section_lengths,
            "segmentation_confidence": confidence
        } 