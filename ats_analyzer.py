
import re
import json
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from collections import Counter

@dataclass
class ATSKeyword:
    keyword: str
    category: str
    importance: float  # 0.0 to 1.0
    found: bool = False
    count: int = 0

@dataclass
class ATSIssue:
    issue_type: str
    severity: str  # "low", "medium", "high", "critical"
    description: str
    suggestion: str
    line_number: int = None

class ATSAnalyzer:
    def __init__(self):
        # Common job-related keywords by category
        self.keyword_categories = {
            "technical_skills": {
                "programming": ["python", "java", "javascript", "c++", "c#", "ruby", "php", "swift", "kotlin", "go", "rust", "scala", "r", "matlab", "sql", "html", "css", "react", "angular", "vue", "node.js", "django", "flask", "spring", "express", "mongodb", "postgresql", "mysql", "redis", "docker", "kubernetes", "aws", "azure", "gcp", "git", "jenkins", "ci/cd", "agile", "scrum"],
                "data_science": ["machine learning", "deep learning", "artificial intelligence", "data analysis", "statistics", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "spark", "hadoop", "tableau", "power bi", "excel", "r", "python", "sql", "etl", "data visualization", "predictive modeling", "nlp", "computer vision"],
                "design": ["adobe creative suite", "photoshop", "illustrator", "indesign", "figma", "sketch", "ui/ux", "user experience", "user interface", "wireframing", "prototyping", "responsive design", "typography", "color theory", "branding", "logo design", "print design", "web design", "graphic design", "visual design"],
                "marketing": ["digital marketing", "social media", "seo", "sem", "ppc", "google ads", "facebook ads", "email marketing", "content marketing", "influencer marketing", "analytics", "google analytics", "facebook insights", "conversion optimization", "a/b testing", "crm", "salesforce", "hubspot", "marketing automation", "brand management"],
                "finance": ["financial modeling", "excel", "vba", "bloomberg", "reuters", "risk management", "portfolio management", "investment analysis", "valuation", "accounting", "quickbooks", "sap", "oracle", "financial statements", "budgeting", "forecasting", "compliance", "audit", "tax", "treasury"],
                "healthcare": ["patient care", "clinical", "medical terminology", "epic", "cerner", "hipaa", "fda", "clinical trials", "pharmaceutical", "biotechnology", "medical devices", "healthcare administration", "nursing", "pharmacy", "radiology", "laboratory", "research", "public health", "epidemiology", "healthcare analytics"],
                "education": ["curriculum development", "lesson planning", "classroom management", "student assessment", "special education", "esl", "tesol", "online learning", "lms", "blackboard", "canvas", "moodle", "educational technology", "instructional design", "academic advising", "student services", "higher education", "k-12", "adult education", "vocational training"]
            },
            "soft_skills": ["leadership", "communication", "teamwork", "problem solving", "critical thinking", "time management", "organization", "adaptability", "creativity", "collaboration", "project management", "customer service", "analytical skills", "attention to detail", "multitasking", "initiative", "flexibility", "stress management", "decision making", "mentoring"],
            "certifications": ["pmp", "cpa", "cfa", "cissp", "aws certified", "microsoft certified", "google certified", "cisco certified", "comptia", "scrum master", "agile", "six sigma", "lean", "itil", "prince2", "salesforce certified", "hubspot certified", "google analytics", "adobe certified", "autodesk certified"],
            "tools": ["microsoft office", "excel", "word", "powerpoint", "outlook", "google workspace", "slack", "teams", "zoom", "trello", "asana", "jira", "confluence", "notion", "airtable", "salesforce", "hubspot", "quickbooks", "adobe creative suite", "autocad", "solidworks", "tableau", "power bi", "spss", "sas", "stata"]
        }
        
        # ATS formatting issues to check
        self.formatting_issues = {
            "headers": ["summary", "experience", "education", "skills", "certifications", "achievements", "projects", "publications", "languages", "interests"],
            "contact_info": ["email", "phone", "linkedin", "github", "portfolio", "website"],
            "date_formats": [r"\d{4}-\d{2}", r"\d{2}/\d{4}", r"\d{2}-\d{4}", r"present", r"current"],
            "action_verbs": ["developed", "implemented", "managed", "created", "designed", "analyzed", "improved", "increased", "decreased", "led", "coordinated", "facilitated", "trained", "mentored", "resolved", "optimized", "streamlined", "launched", "maintained", "supported"]
        }
        
        # Scoring weights
        self.scoring_weights = {
            "keyword_match": 0.4,
            "formatting": 0.25,
            "contact_info": 0.15,
            "action_verbs": 0.1,
            "date_formatting": 0.1
        }

    def analyze_resume(self, resume_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze resume for ATS compatibility"""
        raw_text = resume_data.get("raw_text", "")
        sections = resume_data.get("sections", {})
        
        # Extract text from all sections
        all_text = raw_text
        if isinstance(sections, dict):
            for section_name, section_content in sections.items():
                if isinstance(section_content, str):
                    all_text += " " + section_content
                elif isinstance(section_content, dict) and "content" in section_content:
                    all_text += " " + section_content["content"]
        
        # Normalize text for analysis
        normalized_text = self._normalize_text(all_text)
        
        # Perform analysis
        keyword_analysis = self._analyze_keywords(normalized_text)
        formatting_analysis = self._analyze_formatting(normalized_text, sections)
        contact_analysis = self._analyze_contact_info(normalized_text)
        action_verb_analysis = self._analyze_action_verbs(normalized_text)
        date_analysis = self._analyze_date_formatting(normalized_text)
        
        # Calculate overall score
        overall_score = self._calculate_score(
            keyword_analysis, formatting_analysis, contact_analysis, 
            action_verb_analysis, date_analysis
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            keyword_analysis, formatting_analysis, contact_analysis,
            action_verb_analysis, date_analysis
        )
        
        return {
            "ats_score": overall_score,
            "keyword_analysis": keyword_analysis,
            "formatting_analysis": formatting_analysis,
            "contact_analysis": contact_analysis,
            "action_verb_analysis": action_verb_analysis,
            "date_analysis": date_analysis,
            "recommendations": recommendations,
            "issues": self._identify_issues(
                keyword_analysis, formatting_analysis, contact_analysis,
                action_verb_analysis, date_analysis
            )
        }

    def _normalize_text(self, text: str) -> str:
        """Normalize text for analysis"""
        # Convert to lowercase
        text = text.lower()
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\-\.\,\;\:\!\?]', ' ', text)
        return text.strip()

    def _analyze_keywords(self, text: str) -> Dict[str, Any]:
        """Analyze keyword presence and relevance"""
        results = {
            "total_keywords_found": 0,
            "categories": {},
            "missing_keywords": [],
            "keyword_details": []
        }
        
        total_importance = 0
        found_importance = 0
        
        for category, keywords in self.keyword_categories.items():
            if isinstance(keywords, dict):
                # Handle nested categories (like technical_skills)
                category_results = {
                    "found_keywords": [],
                    "missing_keywords": [],
                    "score": 0,
                    "subcategories": {}
                }
                
                for subcategory, subkeywords in keywords.items():
                    subcategory_results = self._check_keyword_list(text, subkeywords, subcategory)
                    category_results["subcategories"][subcategory] = subcategory_results
                    category_results["found_keywords"].extend(subcategory_results["found_keywords"])
                    category_results["missing_keywords"].extend(subcategory_results["missing_keywords"])
                    category_results["score"] += subcategory_results["score"]
                
                results["categories"][category] = category_results
                results["total_keywords_found"] += len(category_results["found_keywords"])
                found_importance += category_results["score"]
                
            else:
                # Handle flat keyword lists
                category_results = self._check_keyword_list(text, keywords, category)
                results["categories"][category] = category_results
                results["total_keywords_found"] += len(category_results["found_keywords"])
                found_importance += category_results["score"]
            
            total_importance += len(keywords) if isinstance(keywords, list) else sum(len(v) for v in keywords.values())
        
        results["keyword_score"] = found_importance / max(total_importance, 1)
        return results

    def _check_keyword_list(self, text: str, keywords: List[str], category: str) -> Dict[str, Any]:
        """Check for keywords in text"""
        found_keywords = []
        missing_keywords = []
        score = 0
        
        for keyword in keywords:
            # Check for exact match or word boundary match
            pattern = r'\b' + re.escape(keyword.lower()) + r'\b'
            matches = re.findall(pattern, text)
            
            if matches:
                found_keywords.append({
                    "keyword": keyword,
                    "count": len(matches),
                    "category": category
                })
                score += 1
            else:
                missing_keywords.append(keyword)
        
        return {
            "found_keywords": found_keywords,
            "missing_keywords": missing_keywords,
            "score": score,
            "total_keywords": len(keywords)
        }

    def _analyze_formatting(self, text: str, sections: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze resume formatting"""
        results = {
            "has_clear_sections": False,
            "section_count": 0,
            "formatting_score": 0,
            "issues": []
        }
        
        # Check for clear section headers
        section_headers_found = 0
        for header in self.formatting_issues["headers"]:
            if re.search(r'\b' + re.escape(header) + r'\b', text, re.IGNORECASE):
                section_headers_found += 1
        
        results["section_count"] = section_headers_found
        results["has_clear_sections"] = section_headers_found >= 3
        results["formatting_score"] = min(section_headers_found / len(self.formatting_issues["headers"]), 1.0)
        
        # Check for bullet points
        bullet_points = len(re.findall(r'[•\-\*]\s', text))
        if bullet_points < 5:
            results["issues"].append("Consider adding more bullet points to highlight achievements")
        
        return results

    def _analyze_contact_info(self, text: str) -> Dict[str, Any]:
        """Analyze contact information"""
        print(f"DEBUG: Analyzing contact info for text length: {len(text)}")
        print(f"DEBUG: First 200 chars: {text[:200]}")
        
        results = {
            "has_email": False,
            "has_phone": False,
            "has_linkedin": False,
            "contact_score": 0,
            "missing_contact": [],
            "emails_found": [],
            "phones_found": [],
            "linkedin_found": []
        }
        
        # Check for email
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        email_matches = re.findall(email_pattern, text)
        print(f"DEBUG: Email matches found: {email_matches}")
        
        # Also check for email format without @ symbol (like "priyabarke9 gmail.com")
        email_no_at_pattern = r'\b[A-Za-z0-9._%+-]+\s+[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        email_no_at_matches = re.findall(email_no_at_pattern, text)
        print(f"DEBUG: Email no @ matches found: {email_no_at_matches}")
        
        all_emails = email_matches + email_no_at_matches
        if all_emails:
            results["has_email"] = True
            results["emails_found"] = list(set(all_emails))  # Remove duplicates
            results["contact_score"] += 0.4
        
        # Check for phone
        phone_pattern = r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b'
        phone_matches = re.findall(phone_pattern, text)
        print(f"DEBUG: Phone matches found: {phone_matches}")
        
        # Also check for phone with extra spaces and dash (like "415  900-8794")
        phone_extra_spaces_pattern = r'\b\d{3}\s+\d{3}\s*-\s*\d{4}\b'
        phone_extra_spaces_matches = re.findall(phone_extra_spaces_pattern, text)
        print(f"DEBUG: Phone extra spaces matches found: {phone_extra_spaces_matches}")
        
        all_phones = phone_matches + phone_extra_spaces_matches
        if all_phones:
            results["has_phone"] = True
            results["phones_found"] = list(set(all_phones))  # Remove duplicates
            results["contact_score"] += 0.3
        

        
        # Check for LinkedIn
        linkedin_patterns = [
            r'linkedin\.com/in/[^\s]+',
            r'linkedin\.com/profile/[^\s]+',
            r'linkedin\.com/company/[^\s]+',
            r'linkedin'
        ]
        
        all_linkedin = []
        for pattern in linkedin_patterns:
            linkedin_matches = re.findall(pattern, text, re.IGNORECASE)
            all_linkedin.extend(linkedin_matches)
        
        print(f"DEBUG: LinkedIn matches found: {all_linkedin}")
        if all_linkedin:
            results["has_linkedin"] = True
            results["linkedin_found"] = list(set(all_linkedin))  # Remove duplicates
            results["contact_score"] += 0.3
        
        # Identify missing contact info
        if not results["has_email"]:
            results["missing_contact"].append("email")
        if not results["has_phone"]:
            results["missing_contact"].append("phone")
        if not results["has_linkedin"]:
            results["missing_contact"].append("LinkedIn profile")
        
        return results

    def _analyze_action_verbs(self, text: str) -> Dict[str, Any]:
        """Analyze use of action verbs"""
        results = {
            "action_verbs_found": [],
            "action_verb_count": 0,
            "action_verb_score": 0
        }
        
        for verb in self.formatting_issues["action_verbs"]:
            pattern = r'\b' + re.escape(verb) + r'\b'
            matches = re.findall(pattern, text)
            if matches:
                results["action_verbs_found"].append({
                    "verb": verb,
                    "count": len(matches)
                })
                results["action_verb_count"] += len(matches)
        
        results["action_verb_score"] = min(results["action_verb_count"] / 10, 1.0)
        return results

    def _analyze_date_formatting(self, text: str) -> Dict[str, Any]:
        """Analyze date formatting"""
        results = {
            "date_formats_found": [],
            "date_format_score": 0,
            "issues": []
        }
        
        for date_format in self.formatting_issues["date_formats"]:
            if re.search(date_format, text, re.IGNORECASE):
                results["date_formats_found"].append(date_format)
        
        results["date_format_score"] = min(len(results["date_formats_found"]) / 3, 1.0)
        
        if not results["date_formats_found"]:
            results["issues"].append("No clear date formatting found")
        
        return results

    def _calculate_score(self, keyword_analysis: Dict, formatting_analysis: Dict, 
                        contact_analysis: Dict, action_verb_analysis: Dict, 
                        date_analysis: Dict) -> float:
        """Calculate overall ATS score"""
        score = 0
        
        score += keyword_analysis.get("keyword_score", 0) * self.scoring_weights["keyword_match"]
        score += formatting_analysis.get("formatting_score", 0) * self.scoring_weights["formatting"]
        score += contact_analysis.get("contact_score", 0) * self.scoring_weights["contact_info"]
        score += action_verb_analysis.get("action_verb_score", 0) * self.scoring_weights["action_verbs"]
        score += date_analysis.get("date_format_score", 0) * self.scoring_weights["date_formatting"]
        
        return round(score * 100, 1)  # Convert to percentage

    def _generate_recommendations(self, keyword_analysis: Dict, formatting_analysis: Dict,
                                contact_analysis: Dict, action_verb_analysis: Dict,
                                date_analysis: Dict) -> List[str]:
        """Generate improvement recommendations"""
        recommendations = []
        
        # Keyword recommendations
        if keyword_analysis.get("keyword_score", 0) < 0.3:
            recommendations.append("Add more relevant keywords from your target job descriptions")
        
        # Formatting recommendations
        if not formatting_analysis.get("has_clear_sections", False):
            recommendations.append("Use clear section headers (Experience, Education, Skills, etc.)")
        
        # Contact info recommendations
        missing_contact = contact_analysis.get("missing_contact", [])
        if missing_contact:
            recommendations.append(f"Add missing contact information: {', '.join(missing_contact)}")
        
        # Action verb recommendations
        if action_verb_analysis.get("action_verb_count", 0) < 5:
            recommendations.append("Use more action verbs to describe your achievements")
        
        # Date formatting recommendations
        if not date_analysis.get("date_formats_found"):
            recommendations.append("Use consistent date formatting (MM/YYYY or YYYY-MM)")
        
        return recommendations

    def _identify_issues(self, keyword_analysis: Dict, formatting_analysis: Dict,
                        contact_analysis: Dict, action_verb_analysis: Dict,
                        date_analysis: Dict) -> List[Dict[str, Any]]:
        """Identify specific issues with the resume"""
        issues = []
        
        # Critical issues
        if not contact_analysis.get("has_email"):
            issues.append({
                "type": "critical",
                "description": "No email address found",
                "suggestion": "Add a professional email address"
            })
        
        if keyword_analysis.get("keyword_score", 0) < 0.2:
            issues.append({
                "type": "high",
                "description": "Very few relevant keywords found",
                "suggestion": "Review job descriptions and add relevant keywords"
            })
        
        # Medium issues
        if not formatting_analysis.get("has_clear_sections"):
            issues.append({
                "type": "medium",
                "description": "Unclear section structure",
                "suggestion": "Use standard section headers"
            })
        
        if action_verb_analysis.get("action_verb_count", 0) < 3:
            issues.append({
                "type": "medium",
                "description": "Limited use of action verbs",
                "suggestion": "Start bullet points with strong action verbs"
            })
        
        return issues

    def get_job_specific_keywords(self, job_title: str, job_description: str = None) -> List[str]:
        """Extract job-specific keywords from job description"""
        if not job_description:
            return []
        
        # Simple keyword extraction (could be enhanced with NLP)
        words = re.findall(r'\b\w+\b', job_description.lower())
        word_freq = Counter(words)
        
        # Filter out common words and get top keywords
        common_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
        
        keywords = [(word, freq) for word, freq in word_freq.most_common(50) 
                   if word not in common_words and len(word) > 3]
        
        return [word for word, freq in keywords[:20]] 
        