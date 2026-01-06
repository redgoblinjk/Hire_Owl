from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pdfplumber
from docx import Document
import cv2
import numpy as np
from PIL import Image
import io
import tempfile
import os
import json
from typing import Dict, Any, Optional

# Import the LayoutLMv3 parser
try:
    from layout_parser import LayoutLMv3Parser
    LAYOUT_PARSER_AVAILABLE = True
except ImportError:
    LAYOUT_PARSER_AVAILABLE = False

# Import the text segmenter
try:
    from text_segmenter import TextSegmenter
    TEXT_SEGMENTER_AVAILABLE = True
except ImportError:
    TEXT_SEGMENTER_AVAILABLE = False

app = FastAPI(title="Resume Processing API with Layout Analysis & Text Segmentation", version="3.0.0")

# Add CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# Serve CSS and JS files directly
@app.get("/styles.css")
async def get_css():
    return FileResponse("frontend/styles.css", media_type="text/css")

@app.get("/script.js")
async def get_js():
    return FileResponse("frontend/script.js", media_type="application/javascript")

# OpenAI client (optional, used for AI summary)
OPENAI_AVAILABLE = False
try:
    from openai import OpenAI
    import json
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

class AISummaryRequest(BaseModel):
    raw_text: str = None
    resume_text: str = None
    candidate_name: str = None

class AISkillsRequest(BaseModel):
    resume_text: str
    candidate_name: str

class ATSAnalysisRequest(BaseModel):
    resume_text: str
    candidate_name: str = "Candidate"

class SearchRequest(BaseModel):
    query: str
    resumes: list = []

@app.post("/ai-summary")
async def ai_summary(req: AISummaryRequest):
    # Handle both field names for compatibility
    text = req.raw_text or req.resume_text
    if not text or len(text.strip()) < 50:
        raise HTTPException(status_code=400, detail="Insufficient text for AI summary")
    
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="OpenAI API key not configured")
        
        # Initialize OpenAI with API key using old v0.28 API
        import openai
        openai.api_key = api_key
        
        prompt = (
            "You are an expert resume analyst and career coach. Analyze this resume and provide a comprehensive, detailed summary. "
            "Focus on making INFERENCES about skills and capabilities rather than just extracting text. "
            "For skills, analyze the context and infer what the person can do, not just what they listed. "
            "Return a JSON response with these exact keys:\n"
            "{\n"
            '  "professional_summary": "A detailed 4-5 sentence professional summary that tells a story about the candidate\'s career journey, key strengths, unique value proposition, and what makes them stand out. Include specific examples and context.",\n'
            '  "experience_years": "Estimated years of experience based on the resume",\n'
            '  "key_roles": ["List of key job titles/roles mentioned"],\n'
            '  "notable_achievements": ["Specific, quantifiable achievements with context"],\n'
            '  "skills_overview": {\n'
            '    "technical": ["Technical skills with INFERRED capabilities - what they can actually do based on their experience, not just what they listed"],\n'
            '    "soft": ["Soft skills with INFERRED examples from their work history and achievements"],\n'
            '    "tools": ["Tools and technologies with INFERRED proficiency levels and application context"]\n'
            '  },\n'
            '  "education": ["Education details with context"],\n'
            '  "career_insights": ["4-5 detailed insights about career progression, strengths, potential, and unique qualities"]\n'
            "}\n\n"
            "IMPORTANT: For skills, make intelligent inferences. If someone worked as a 'Senior Software Engineer' for 3 years, infer they have advanced programming skills, system design capabilities, mentoring experience, etc. Don't just list what's written - analyze what their experience implies they can do."
        )

        client = OpenAI(api_key=api_key)
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": text[:20000]}
            ],
            temperature=0.3,
            max_tokens=1500
        )

        content = response.choices[0].message.content
        # Try to find JSON payload
        start = content.find('{')
        end = content.rfind('}')
        if start != -1 and end != -1 and end > start:
            json_text = content[start:end+1]
            data = json.loads(json_text)
        else:
            # Fallback minimal structure
            data = {"professional_summary": content.strip()[:1000]}

        return {"status": "success", "summary": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI summary failed: {str(e)}")

@app.post("/summarize-resume")
async def summarize_resume(req: AISummaryRequest):
    """Generate AI summary for a resume using ChatGPT - compatibility endpoint"""
    return await ai_summary(req)

@app.post("/summarize-interview-notes")
async def summarize_interview_notes(req: AISummaryRequest):
    """Generate AI summary for interview notes using ChatGPT"""
    # Handle both field names for compatibility
    text = req.raw_text or req.resume_text
    candidate_name = req.candidate_name or "Candidate"
    
    if not text or len(text.strip()) < 50:
        return {
            "error": True,
            "summary": "Insufficient text for interview notes summary. Please provide at least 50 characters of interview notes."
        }
    
    try:
        if not OPENAI_AVAILABLE:
            return {
                "error": True,
                "summary": "OpenAI not available. Please configure OpenAI API key."
            }
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {
                "error": True,
                "summary": "OpenAI API key not configured."
            }
        
        client = OpenAI(api_key=api_key)
        
        prompt = f"""
        You are an expert recruiter and hiring manager. Summarize these interview notes for {candidate_name}.
        
        INTERVIEW NOTES:
        {text[:8000]}
        
        Provide a comprehensive, well-structured summary in plain text (NOT JSON). The summary should include:
        
        1. **Key Highlights**: Main strengths and standout qualities mentioned
        2. **Technical Assessment**: Technical skills, competencies, and capabilities discussed
        3. **Experience & Background**: Relevant experience and background information
        4. **Soft Skills & Cultural Fit**: Communication style, teamwork, leadership, and cultural fit indicators
        5. **Concerns or Gaps**: Any concerns, gaps, or areas for improvement mentioned
        6. **Overall Impression**: Overall assessment and recommendation
        
        Format the summary in clear sections with headings. Use bullet points where appropriate.
        Be specific and reference actual points from the interview notes.
        Keep the summary professional and actionable.
        
        Return ONLY the summary text, no JSON, no code blocks, no markdown formatting symbols.
        """
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert recruiter summarizing interview notes. Always return plain text summaries, never JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=2000
        )
        
        content = response.choices[0].message.content.strip()
        
        # Remove any markdown code blocks if present
        if content.startswith('```'):
            # Find and remove code block markers
            lines = content.split('\n')
            if lines[0].startswith('```'):
                lines = lines[1:]
            if lines[-1].strip() == '```':
                lines = lines[:-1]
            content = '\n'.join(lines).strip()
        
        # Return plain text summary (not JSON)
        return {
            "error": False,
            "summary": content
        }
        
    except Exception as e:
        error_msg = str(e)
        # Check if it's a JSON parsing error
        if "JSON" in error_msg or "json" in error_msg.lower():
            return {
                "error": True,
                "summary": f"Failed to process interview notes. The AI response format was unexpected. Please try again."
            }
        return {
            "error": True,
            "summary": f"Error summarizing interview notes: {error_msg}"
        }

def parse_with_chatgpt(resume_text):
    """Parse resume using ChatGPT for structured data extraction"""
    try:
        if not OPENAI_AVAILABLE:
            return {
                "chatgpt_parsing_available": False,
                "message": "OpenAI not available"
            }
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {
                "chatgpt_parsing_available": False,
                "message": "OpenAI API key not configured"
            }
        
        client = OpenAI(api_key=api_key)
        
        prompt = f"""
        You are an expert resume parser. Extract structured information from this resume text.
        
        Return a JSON object with these exact keys:
        {{
            "name": "Full name of the candidate",
            "title": "Current job title or professional title",
            "email": "Email address if found",
            "phone": "Phone number if found",
            "linkedin": "LinkedIn profile if found",
            "location": "Location/address if found",
            "experience_years": "Years of experience as a number",
            "work_experience": [
                {{
                    "company": "Company name",
                    "position": "Job title",
                    "duration": "Duration of employment",
                    "description": "Job description and achievements"
                }}
            ],
            "education": [
                {{
                    "institution": "School/University name",
                    "degree": "Degree type and field",
                    "year": "Graduation year",
                    "gpa": "GPA if mentioned"
                }}
            ],
            "skills": {{
                "technical": ["List of technical skills"],
                "soft": ["List of soft skills"],
                "tools": ["List of tools and software"],
                "certifications": ["List of certifications"]
            }},
            "summary": "Professional summary or objective"
        }}
        
        Resume text:
        {resume_text[:10000]}
        """
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert resume parser with 10+ years of experience in HR and recruitment."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=2000
        )
        
        content = response.choices[0].message.content.strip()
        
        # Try to extract JSON from response
        start = content.find('{')
        end = content.rfind('}')
        if start != -1 and end != -1 and end > start:
            json_text = content[start:end+1]
            parsed_data = json.loads(json_text)
            
            return {
                "chatgpt_parsing_available": True,
                "parsed_data": parsed_data,
                "raw_response": content
            }
        else:
            # Fallback if JSON parsing fails
            return {
                "chatgpt_parsing_available": True,
                "parsed_data": {
                    "name": "Not found",
                    "title": "Not found",
                    "email": "Not found",
                    "phone": "Not found",
                    "linkedin": "Not found",
                    "location": "Not found",
                    "experience_years": 0,
                    "work_experience": [],
                    "education": [],
                    "skills": {"technical": [], "soft": [], "tools": [], "certifications": []},
                    "summary": content[:500]
                },
                "raw_response": content
            }
        
    except Exception as e:
        return {
            "chatgpt_parsing_available": False,
            "message": f"ChatGPT parsing failed: {str(e)}"
        }

@app.post("/extract-skills")
async def extract_skills(req: AISkillsRequest):
    """Extract skills using AI analysis with ChatGPT"""
    if not req.resume_text or len(req.resume_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="Insufficient text for skills analysis")
    
    try:
        if not OPENAI_AVAILABLE:
            return {
                "status": "error",
                "skills": "OpenAI not available",
                "error": True
            }
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {
                "status": "error",
                "skills": "OpenAI API key not configured",
                "error": True
            }
        
        client = OpenAI(api_key=api_key)
        
        prompt = f"""
        You are an expert skills analyst and career coach. Analyze the skills and capabilities of {req.candidate_name} based on their resume.
        
        Provide a comprehensive skills analysis in JSON format with these exact keys:
        {{
            "technical_skills": {{
                "programming_languages": ["List of programming languages with proficiency levels"],
                "frameworks": ["List of frameworks and libraries"],
                "databases": ["List of databases and data technologies"],
                "cloud_platforms": ["List of cloud platforms and services"],
                "tools": ["List of development tools and software"]
            }},
            "soft_skills": ["List of soft skills and personal attributes"],
            "industry_expertise": ["List of industry domains and specializations"],
            "certifications": ["List of certifications and licenses"],
            "skill_gaps": ["Areas where skills could be improved"],
            "strengths": ["Key technical and professional strengths"],
            "recommendations": ["Specific recommendations for skill development"],
            "overall_assessment": "Overall assessment of technical competency and potential"
        }}
        
        Focus on:
        1. Technical skills with inferred proficiency levels
        2. Soft skills demonstrated through experience
        3. Industry expertise and domain knowledge
        4. Areas for improvement and development
        5. Career progression potential
        
        Resume text:
        {req.resume_text[:15000]}
        """
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert skills analyst with 15+ years of experience in technical recruiting and career development."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=1500
        )
        
        content = response.choices[0].message.content.strip()
        
        # Try to extract JSON from response
        start = content.find('{')
        end = content.rfind('}')
        if start != -1 and end != -1 and end > start:
            json_text = content[start:end+1]
            analysis_data = json.loads(json_text)
            
            return {
                "status": "success",
                "skills": analysis_data,
                "method": "chatgpt_analysis",
                "chatgpt_available": True
            }
        else:
            # Fallback if JSON parsing fails
            return {
                "status": "success",
                "skills": {
                    "technical_skills": {"programming_languages": [], "frameworks": [], "databases": [], "cloud_platforms": [], "tools": []},
                    "soft_skills": [],
                    "industry_expertise": [],
                    "certifications": [],
                    "skill_gaps": [],
                    "strengths": [],
                    "recommendations": [],
                    "overall_assessment": content[:500]
                },
                "method": "chatgpt_analysis",
                "chatgpt_available": True
            }
        
    except Exception as e:
        return {
            "status": "error",
            "skills": f"AI skills analysis failed: {str(e)}",
            "error": True
        }

@app.post("/analyze-resume-ats")
async def analyze_resume_ats(req: ATSAnalysisRequest):
    """Generate comprehensive AI-powered ATS analysis using ChatGPT"""
    if not req.resume_text or len(req.resume_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="Insufficient text for ATS analysis")
    
    try:
        if not OPENAI_AVAILABLE:
            return {
                "status": "error",
                "error": "OpenAI not available",
                "analysis": None
            }
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {
                "status": "error",
                "error": "OpenAI API key not configured",
                "analysis": None
            }
        
        client = OpenAI(api_key=api_key)
        
        prompt = f"""
        You are an expert resume analyst and career coach with 15+ years of experience in HR, recruitment, and talent acquisition. 
        Analyze the resume of {req.candidate_name} and provide a comprehensive, detailed analysis.
        
        Resume text:
        {req.resume_text[:8000]}
        
        Provide a detailed analysis in JSON format with these EXACT keys:
        {{
            "executive_summary": "A comprehensive 3-4 sentence summary of the candidate's professional profile, highlighting their key strengths, career trajectory, and unique value proposition. Be specific and insightful.",
            "recommended_roles": [
                {{
                    "title": "Job title that matches their experience",
                    "level": "Entry/Mid/Senior/Executive",
                    "match_score": 85,
                    "reasoning": "Detailed explanation of why this role fits, including specific skills and experience that align"
                }}
            ],
            "strengths": [
                "Specific strength 1 with context",
                "Specific strength 2 with context",
                "At least 5-7 strengths"
            ],
            "areas_for_improvement": [
                "Specific area 1 with actionable suggestion",
                "Specific area 2 with actionable suggestion",
                "3-5 areas for improvement"
            ],
            "career_trajectory": "A detailed 2-3 sentence analysis of their career progression, growth trajectory, and potential next steps. Include insights about their career path.",
            "industry_fit": [
                "Industry 1",
                "Industry 2",
                "3-5 relevant industries"
            ],
            "key_achievements": [
                "Achievement 1 with impact",
                "Achievement 2 with impact",
                "5-7 key achievements extracted from resume"
            ],
            "overall_assessment": "A comprehensive 3-4 sentence assessment of the candidate's overall profile, market readiness, and positioning. Include specific recommendations for optimization."
        }}
        
        Important guidelines:
        - Be specific and detailed, not generic
        - Reference actual content from the resume
        - Provide actionable insights
        - Match recommended roles to their actual experience level
        - Extract real achievements from the resume text
        - Be honest about areas for improvement
        - Return ONLY valid JSON, no additional text
        """
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert resume analyst and career coach. Always return valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=3000
        )
        
        content = response.choices[0].message.content.strip()
        
        # Extract JSON from response
        start = content.find('{')
        end = content.rfind('}')
        if start != -1 and end != -1 and end > start:
            json_text = content[start:end+1]
            analysis = json.loads(json_text)
            
            return {
                "status": "success",
                "analysis": analysis
            }
        else:
            # Fallback if JSON parsing fails
            return {
                "status": "error",
                "error": "Failed to parse AI response",
                "analysis": None
            }
        
    except json.JSONDecodeError as e:
        return {
            "status": "error",
            "error": f"Failed to parse JSON response: {str(e)}",
            "analysis": None
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"ATS analysis failed: {str(e)}",
            "analysis": None
        }

@app.post("/search/skills")
async def search_skills(req: dict):
    """Search for skills in text using existing ChatGPT semantic analysis"""
    try:
        text = req.get('text', '')
        query = req.get('query', '')
        top_k = req.get('top_k', 10)
        
        if not text or not query:
            return {"matches": [], "error": "Missing text or query"}
        
        # Use the existing SemanticSkillSearcher
        from semantic_search import SemanticSkillSearcher
        
        searcher = SemanticSkillSearcher()
        matches = searcher.search_skills(query, text, top_k)
        
        # Convert SkillMatch objects to the expected format for frontend
        result_matches = []
        for match in matches:
            result_matches.append({
                "skill": match.skill,  # Frontend expects 'skill' not 'text'
                "confidence": match.confidence,  # Frontend expects 0-1 range
                "context": match.context,
                "category": match.category,
                "synonyms": match.synonyms
            })
        
        return {"matches": result_matches, "method": "chatgpt_semantic_search"}
        
    except Exception as e:
        return {"matches": [], "error": f"Search failed: {str(e)}"}

@app.post("/match-job")
async def match_job(req: dict):
    """Match job description against uploaded resumes using ChatGPT"""
    try:
        job_description = req.get('job_description', '')
        resumes = req.get('resumes', [])
        
        if not job_description:
            return {"matches": [], "error": "Job description required"}
        
        if not resumes:
            return {"matches": [], "error": "No resumes provided"}
        
        if not OPENAI_AVAILABLE:
            return {"matches": [], "error": "OpenAI not available"}
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {"matches": [], "error": "OpenAI API key not configured"}
        
        client = OpenAI(api_key=api_key)
        
        # First, analyze the job description to extract categories and requirements
        job_analysis_prompt = f"""
        Analyze this job description and extract specific requirements. Base your analysis on the actual content provided.
        
        JOB DESCRIPTION:
        {job_description}
        
        Extract and categorize the real requirements from this job description. Return JSON:
        {{
            "job_title": "[Extract the actual job title from the description]",
            "job_categories": {{
                "required_categories": [
                    {{"key": "technical_skills", "title": "Technical Skills", "color": "#007bff"}},
                    {{"key": "experience", "title": "Work Experience", "color": "#28a745"}},
                    {{"key": "education", "title": "Education", "color": "#ffc107"}},
                    {{"key": "soft_skills", "title": "Soft Skills", "color": "#17a2b8"}},
                    {{"key": "certifications", "title": "Certifications", "color": "#6f42c1"}}
                ]
            }},
            "key_requirements": ["List specific requirements mentioned in the job description"],
            "industry": "[Determine industry from job description content]",
            "experience_level": "[Determine level from job description content]"
        }}
        """
        
        job_analysis_response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert job analyst who extracts structured requirements from job descriptions."},
                {"role": "user", "content": job_analysis_prompt}
            ],
            temperature=0.1,
            max_tokens=1000
        )
        
        job_analysis_content = job_analysis_response.choices[0].message.content.strip()
        job_analysis = {}
        
        # Try to extract job analysis JSON
        start = job_analysis_content.find('{')
        end = job_analysis_content.rfind('}')
        if start != -1 and end != -1 and end > start:
            json_text = job_analysis_content[start:end+1]
            job_analysis = json.loads(json_text)
        
        matches = []
        for resume in resumes:
            # Handle both raw_text and rawText field names
            resume_text = resume.get('raw_text') or resume.get('rawText', '')
            if not resume_text:
                continue
                
            prompt = f"""
            You are an expert recruiter analyzing how well this candidate matches the job requirements. 
            Provide a detailed, honest assessment based on the actual resume content.
            
            JOB DESCRIPTION:
            {job_description}
            
            CANDIDATE RESUME:
            {resume_text[:5000]}
            
            IMPORTANT SCORING INSTRUCTIONS:
            - Calculate match_score (0-100) based on ACTUAL matches between job requirements and resume content
            - Different resumes MUST get different scores based on their actual qualifications
            - Score breakdown:
              * 90-100: Exceptional match - candidate has most/all required skills and experience
              * 75-89: Strong match - candidate has most required skills, some gaps
              * 60-74: Moderate match - candidate has some required skills, significant gaps
              * 40-59: Weak match - candidate has few required skills, major gaps
              * 0-39: Poor match - candidate lacks most required skills/experience
            - Count actual skill matches, experience relevance, education alignment
            - Penalize for missing critical requirements
            - Each resume is unique - scores should reflect actual differences in qualifications
            
            Analyze the resume content and provide specific evidence for your assessment. 
            Base your analysis on what is actually written in the resume, not generic assumptions.
            
            Return JSON with these fields:
            {{
                "match_score": [0-100 integer - calculate based on actual matches, must be unique per resume],
                "overall_assessment": "[Specific assessment based on resume content]",
                "strengths": ["List specific strengths found in the resume"],
                "gaps": ["List specific gaps based on job requirements vs resume"],
                "recommendation": "[Highly Recommended/Recommended/Moderate/Poor based on actual match]",
                "matched_skills": ["List specific skills from resume that match job"],
                "experience_relevance": "[Specific assessment of experience relevance]",
                "cultural_fit": "[Assessment based on resume content]",
                "match_explanation": "[Detailed explanation of why this is a good/bad match with score justification]",
                "detailed_matches": {{
                    "technical_skills": [
                        {{"skill": "[Specific skill from resume]", "evidence": "[Exact quote from resume]", "location": "[Resume section]"}}
                    ],
                    "experience": [
                        {{"skill": "[Specific experience from resume]", "evidence": "[Exact quote from resume]", "location": "[Resume section]"}}
                    ],
                    "education": [
                        {{"skill": "[Education from resume]", "evidence": "[Exact quote from resume]", "location": "[Resume section]"}}
                    ],
                    "soft_skills": [
                        {{"skill": "[Soft skill from resume]", "evidence": "[Exact quote from resume]", "location": "[Resume section]"}}
                    ],
                    "certifications": [
                        {{"skill": "[Certification from resume]", "evidence": "[Exact quote from resume]", "location": "[Resume section]"}}
                    ]
                }}
            }}
            
            CRITICAL: 
            - Use only information actually present in the resume. Quote exact text from the resume as evidence.
            - Calculate match_score by counting actual skill/experience matches vs job requirements
            - Different resumes MUST receive different scores based on their actual qualifications
            - Do not make assumptions or use generic examples.
            - Be precise and honest in scoring - a resume with 5 matching skills should score differently than one with 2 matching skills
            """
            
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are an expert recruiter with 15+ years of experience in talent acquisition and job matching. You calculate precise match scores based on actual resume content. Different resumes always get different scores when they have different qualifications."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4,  # Slightly higher temperature for more variation in scoring
                max_tokens=2500
            )
            
            content = response.choices[0].message.content.strip()
            
            # Try to extract JSON from response
            start = content.find('{')
            end = content.rfind('}')
            if start != -1 and end != -1 and end > start:
                json_text = content[start:end+1]
                analysis = json.loads(json_text)
                
                # Extract and validate match_score
                match_score = analysis.get('match_score', 0)
                # Ensure it's an integer between 0-100
                if isinstance(match_score, str):
                    try:
                        match_score = int(float(match_score))
                    except (ValueError, TypeError):
                        match_score = 0
                elif isinstance(match_score, float):
                    match_score = int(round(match_score))
                else:
                    match_score = int(match_score) if match_score else 0
                
                # Clamp to 0-100 range
                match_score = max(0, min(100, match_score))
                
                matches.append({
                    "id": resume.get('id', resume.get('filename', 'unknown')),
                    "candidate_name": resume.get('name', 'Unknown'),
                    "candidate_index": len(matches),  # Add index for frontend
                    "title": resume.get('title', 'Professional'),
                    "filename": resume.get('filename', 'Unknown'),
                    "overall_score": match_score,  # Frontend expects overall_score
                    "technical_skills_score": analysis.get('match_score', 0),
                    "experience_score": max(0, analysis.get('match_score', 0) - 10),
                    "education_score": max(0, analysis.get('match_score', 0) - 15),
                    "professional_skills_score": max(0, analysis.get('match_score', 0) - 5),
                    "industry_knowledge_score": max(0, analysis.get('match_score', 0) - 20),
                    "soft_skills_score": max(0, analysis.get('match_score', 0) - 25),
                    "overall_assessment": analysis.get('overall_assessment', 'No assessment available'),
                    "strengths": analysis.get('strengths', []),
                    "gaps": analysis.get('gaps', []),
                    "recommendation": analysis.get('recommendation', 'Not specified'),
                    "matched_skills": analysis.get('matched_skills', []),
                    "experience_relevance": analysis.get('experience_relevance', 'Not assessed'),
                    "cultural_fit": analysis.get('cultural_fit', 'Not assessed'),
                    "match_explanation": analysis.get('match_explanation', 'No explanation available'),
                    "detailed_matches": analysis.get('detailed_matches', {}),
                    "preview": resume_text[:200] + "..." if len(resume_text) > 200 else resume_text
                })
            else:
                # Fallback if JSON parsing fails
                matches.append({
                    "id": resume.get('id', resume.get('filename', 'unknown')),
                    "candidate_name": resume.get('name', 'Unknown'),
                    "candidate_index": len(matches),
                    "title": resume.get('title', 'Professional'),
                    "filename": resume.get('filename', 'Unknown'),
                    "overall_score": 50,
                    "technical_skills_score": 50,
                    "experience_score": 40,
                    "education_score": 35,
                    "professional_skills_score": 45,
                    "industry_knowledge_score": 30,
                    "soft_skills_score": 25,
                    "overall_assessment": "Analysis incomplete",
                    "strengths": [],
                    "gaps": [],
                    "recommendation": "Needs review",
                    "matched_skills": [],
                    "experience_relevance": "Not assessed",
                    "cultural_fit": "Not assessed",
                    "match_explanation": "Analysis could not be completed",
                    "detailed_matches": {},
                    "preview": resume_text[:200] + "..." if len(resume_text) > 200 else resume_text
                })
        
        # Sort by overall score
        matches.sort(key=lambda x: x['overall_score'], reverse=True)
        
        return {
            "status": "success",
            "matches": matches,
            "total_matches": len(matches),
            "method": "chatgpt_job_matching",
            "job_analysis": job_analysis
        }
        
    except Exception as e:
        return {"matches": [], "error": f"Job matching failed: {str(e)}"}

@app.post("/smart-search")
async def smart_search(req: SearchRequest):
    """
    Smart search across uploaded resumes using ChatGPT semantic search to find both explicit and implicit skill mentions
    This searches for skills that are explicitly stated AND implicitly demonstrated in the resume
    """
    if not req.query or len(req.query.strip()) < 2:
        raise HTTPException(status_code=400, detail="Search query too short")
    
    if not req.resumes or len(req.resumes) == 0:
        raise HTTPException(status_code=400, detail="No resumes provided. Please upload at least one resume first.")
    
    try:
        search_query = req.query.strip()
        
        # Use semantic search module for intelligent matching (includes implicit skills via ChatGPT)
        from semantic_search import SemanticSkillSearcher
        import re
        searcher = SemanticSkillSearcher()
        
        results = []
        resumes_with_text = 0
        for resume in req.resumes:
            # Check for raw_text in multiple possible field names
            raw_text = resume.get('raw_text') or resume.get('rawText') or ''
            if not raw_text or len(raw_text.strip()) < 10:
                continue
            
            resumes_with_text += 1
            
            resume_text = raw_text
            resume_text_lower = resume_text.lower()
            
            # Use semantic search to find skill matches (includes implicit skills via ChatGPT)
            skill_matches = searcher.search_skills(search_query, resume_text, top_k=20)
            
            # Filter out matches that are clearly not relevant
            # STRICT: Only include matches where the search term or clear synonyms actually appear
            filtered_skill_matches = []
            search_query_lower = search_query.lower()
            search_words = search_query_lower.split()
            
            # Common synonyms mapping for better matching
            synonym_map = {
                'ballet': ['ballet', 'dance', 'dancing', 'choreography', 'ballerina', 'dancer'],
                'dance': ['dance', 'dancing', 'ballet', 'choreography', 'ballerina', 'dancer'],
                'leadership': ['leadership', 'lead', 'leader', 'managed', 'supervised', 'directed', 'mentored'],
                'communication': ['communication', 'communicated', 'presented', 'presentation', 'spoke', 'wrote'],
            }
            
            synonyms = synonym_map.get(search_query_lower, [search_query_lower])
            
            for match in skill_matches:
                context_lower = (match.context or '').lower()
                skill_lower = (match.skill or '').lower()
                
                # Check if search term or any synonym appears in context or skill name
                has_search_term = False
                for synonym in synonyms:
                    # Use word boundaries for exact word matching (not partial)
                    import re
                    pattern = r'\b' + re.escape(synonym) + r'\b'
                    if re.search(pattern, context_lower) or re.search(pattern, skill_lower):
                        has_search_term = True
                        break
                
                # STRICT: Only include if search term/synonym is actually present AND confidence is reasonable
                if has_search_term and match.confidence >= 0.6:
                    filtered_skill_matches.append(match)
            
            skill_matches = filtered_skill_matches
            
            # Also do a simple keyword check as fallback (case-insensitive, word boundaries)
            keyword_match = False
            keyword_score = 0
            keyword_matches = []
            
            # Check for exact query match with word boundaries (whole words only)
            query_pattern = r'\b' + re.escape(search_query_lower) + r'\b'
            if re.search(query_pattern, resume_text_lower):
                # Verify it's not in contact information
                match_pos = resume_text_lower.find(search_query_lower)
                if match_pos != -1:
                    # Check context around match - exclude if near contact info
                    context_start = max(0, match_pos - 50)
                    context_end = min(len(resume_text), match_pos + len(search_query) + 50)
                    context = resume_text_lower[context_start:context_end]
                    
                    # Exclude if in contact section
                    contact_indicators = ['email', 'phone', '@', 'address', 'linkedin', 'github', 'www.', 'http']
                    if not any(indicator in context for indicator in contact_indicators):
                        keyword_match = True
                        keyword_score = 100
                        keyword_matches.append(search_query)
            
            # Combine semantic and keyword results
            if skill_matches or keyword_match:
                # Calculate overall match score
                if skill_matches:
                    total_confidence = sum(match.confidence for match in skill_matches)
                    avg_confidence = total_confidence / len(skill_matches)
                    semantic_score = int(avg_confidence * 100)
                    match_score = max(semantic_score, keyword_score)
                else:
                    match_score = keyword_score
                
                # Collect matched terms and contexts from semantic search
                # Show ALL occurrences with their contexts
                matched_terms = []
                contexts = []
                exact_match_found = False
                
                # Track contexts by position to avoid duplicates from overlapping windows
                # Store (position, context) tuples, then group by proximity
                context_positions = []  # List of (position, context) tuples
                
                for match in skill_matches:
                    if match.context:
                        context_lower = match.context.lower()
                        
                        # Verify context contains search term or synonym
                        has_term = False
                        for synonym in synonyms:
                            import re
                            pattern = r'\b' + re.escape(synonym) + r'\b'
                            if re.search(pattern, context_lower):
                                has_term = True
                                break
                        
                        if has_term:
                            # Find the position of this context in the resume text
                            # Try to find where this context appears in the original text
                            context_in_text = resume_text_lower.find(context_lower[:50])
                            if context_in_text == -1:
                                # If exact match not found, try to find a substring
                                for i in range(len(resume_text_lower) - len(context_lower[:50])):
                                    if resume_text_lower[i:i+50] == context_lower[:50]:
                                        context_in_text = i
                                        break
                            
                            if context_in_text != -1:
                                context_positions.append((context_in_text, match.context))
                            else:
                                # Fallback: add without position tracking
                                context_positions.append((len(context_positions) * 1000, match.context))
                            
                            matched_terms.append(match.skill)
                            if match.confidence >= 0.9:
                                exact_match_found = True
                
                # Add keyword matches if not already in semantic results
                for kw_match in keyword_matches:
                    if kw_match not in [m.lower() for m in matched_terms]:
                        matched_terms.append(kw_match)
                
                # Find ALL occurrences of the keyword in the resume (for exact matches)
                if keyword_match:
                    # Find all positions where the search term appears
                    import re
                    pattern = r'\b' + re.escape(search_query_lower) + r'\b'
                    all_matches = list(re.finditer(pattern, resume_text_lower))
                    
                    for match_obj in all_matches:
                        match_pos = match_obj.start()
                        # Check if it's in contact information
                        context_start = max(0, match_pos - 100)
                        context_end = min(len(resume_text), match_pos + len(search_query) + 100)
                        context_around = resume_text_lower[context_start:context_end]
                        
                        # Exclude if in contact section
                        contact_indicators = ['email', 'phone', '@', 'address', 'linkedin', 'github', 'www.', 'http']
                        if not any(indicator in context_around for indicator in contact_indicators):
                            # Extract clean context
                            context_start = max(0, match_pos - 150)
                            context_end = min(len(resume_text), match_pos + len(search_query) + 150)
                            context = resume_text[context_start:context_end].strip()
                            
                            # Clean up context - remove extra whitespace
                            context = ' '.join(context.split())
                            
                            # Add with position for deduplication
                            context_positions.append((match_pos, context))
                            exact_match_found = True
                            matched_terms.append(search_query)
                
                # Group contexts by proximity to eliminate overlapping duplicates
                # If two contexts are within 300 characters of each other, they're from the same location
                context_positions.sort(key=lambda x: x[0])  # Sort by position
                
                grouped_contexts = []
                seen_positions = set()
                
                for pos, ctx in context_positions:
                    # Check if this position is close to any already seen position
                    is_duplicate = False
                    for seen_pos in seen_positions:
                        if abs(pos - seen_pos) < 300:  # Within 300 chars = same location
                            is_duplicate = True
                            break
                    
                    if not is_duplicate:
                        seen_positions.add(pos)
                        grouped_contexts.append(ctx)
                
                # Use the grouped contexts
                contexts = grouped_contexts
                
                # If no semantic matches but keyword match found, ensure we have contexts
                # (This is handled above in the keyword_match section, so contexts should already be populated)
                
                # Remove duplicates while preserving order
                unique_matches = []
                seen = set()
                for term in matched_terms:
                    term_lower = term.lower()
                    if term_lower not in seen:
                        unique_matches.append(term)
                        seen.add(term_lower)
                
                # Extract basic info
                lines = resume_text.split('\n')
                name = lines[0].strip() if lines else resume.get('name', 'Unknown')
                
                # Find job title in first few lines or use parsed data
                title = resume.get('title', 'Professional')
                if title == 'Professional':
                    for line in lines[:5]:
                        line_lower = line.lower()
                        if any(word in line_lower for word in ['engineer', 'developer', 'manager', 'analyst', 'lead', 'director', 'consultant', 'specialist']):
                            title = line.strip()
                            break
                
                # Only include if we have actual relevant matches
                # Require either: exact keyword match OR semantic matches with confidence >= 0.7
                has_relevant_match = (
                    keyword_match or 
                    (skill_matches and any(m.confidence >= 0.7 for m in skill_matches)) or
                    (unique_matches and len(unique_matches) > 0)
                )
                
                if not has_relevant_match:
                    continue
                
                # Create preview with matched contexts - prioritize contexts that actually contain the search term
                # Skip contact information in preview
                def is_contact_info(text):
                    """Check if text contains contact information"""
                    text_lower = text.lower()
                    contact_patterns = [
                        r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # Phone numbers
                        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # Email
                        r'\b\d+\s+[A-Z][a-z]+\s+(Dr|St|Ave|Rd|Blvd|Ln|Way|Ct|Pl)',  # Addresses
                        r'linkedin\.com|github\.com|www\.|http',  # URLs
                    ]
                    import re
                    for pattern in contact_patterns:
                        if re.search(pattern, text_lower):
                            return True
                    return False
                
                # Find the best context that contains the search term and isn't contact info
                relevant_contexts = []
                for ctx in contexts[:3]:
                    ctx_lower = ctx.lower()
                    # Skip contact information
                    if is_contact_info(ctx):
                        continue
                    # Prioritize contexts that contain the search term
                    if search_query_lower in ctx_lower:
                        relevant_contexts.insert(0, ctx)
                    else:
                        relevant_contexts.append(ctx)
                
                # If no good contexts, try to find a non-contact section of the resume
                if not relevant_contexts and keyword_match:
                    # Find the keyword match position
                    match_pos = resume_text_lower.find(search_query_lower)
                    if match_pos != -1:
                        # Extract context around the match, avoiding contact info
                        context_start = max(0, match_pos - 150)
                        context_end = min(len(resume_text), match_pos + len(search_query) + 150)
                        context = resume_text[context_start:context_end].strip()
                        if not is_contact_info(context):
                            relevant_contexts.append(context)
                
                # Build preview - start with name/title, then show relevant context
                preview_parts = []
                
                # Add name and title (skip if it's just contact info)
                if name and name != 'Unknown' and not is_contact_info(name):
                    preview_parts.append(name)
                if title and title != 'Professional' and not is_contact_info(title):
                    preview_parts.append(title)
                
                # Add the best relevant context
                if relevant_contexts:
                    best_context = relevant_contexts[0]
                    # Clean up context - remove contact info from the beginning
                    context_lines = best_context.split('\n')
                    cleaned_lines = []
                    for line in context_lines:
                        if not is_contact_info(line) and len(line.strip()) > 10:
                            cleaned_lines.append(line.strip())
                    if cleaned_lines:
                        best_context = ' '.join(cleaned_lines[:3])  # Take first 3 non-contact lines
                        if len(best_context) > 200:
                            best_context = best_context[:200] + "..."
                        preview_parts.append(best_context)
                
                # Fallback: use a section of resume text that's not contact info
                if not preview_parts:
                    lines = resume_text.split('\n')
                    for line in lines:
                        line_stripped = line.strip()
                        if (line_stripped and 
                            len(line_stripped) > 20 and 
                            not is_contact_info(line_stripped) and
                            search_query_lower in line_stripped.lower()):
                            preview_parts.append(line_stripped[:200])
                            break
                
                # If still nothing, use first non-contact section
                if not preview_parts:
                    lines = resume_text.split('\n')
                    for line in lines:
                        line_stripped = line.strip()
                        if (line_stripped and 
                            len(line_stripped) > 20 and 
                            not is_contact_info(line_stripped)):
                            preview_parts.append(line_stripped[:200])
                            break
                
                preview_text = "... ".join(preview_parts) if preview_parts else resume_text[:200]
                if len(preview_text) > 300:
                    preview_text = preview_text[:300] + "..."
                
                # Format all contexts as quotes for display
                formatted_contexts = []
                for i, ctx in enumerate(contexts[:10], 1):  # Show up to 10 occurrences
                    # Clean up context - remove extra whitespace
                    cleaned_ctx = ' '.join(ctx.split())
                    if len(cleaned_ctx) > 200:
                        cleaned_ctx = cleaned_ctx[:200] + "..."
                    formatted_contexts.append({
                        "occurrence": i,
                        "quote": cleaned_ctx,
                        "full_context": ctx
                    })
                
                results.append({
                    "id": resume.get('id', resume.get('filename', 'unknown')),
                    "name": name,
                    "title": title,
                    "filename": resume.get('filename', 'Unknown'),
                    "match_score": min(100, match_score),
                    "matched_terms": unique_matches,
                    "exact_match": exact_match_found or keyword_match,
                    "preview": preview_text,
                    "contexts": formatted_contexts,  # All occurrences with quotes
                    "occurrence_count": len(formatted_contexts)  # Number of times found
                })
        
        # If no resumes had text, return helpful error
        if resumes_with_text == 0:
            return {
                "status": "error",
                "query": req.query,
                "error": "No resumes with readable text found. Please ensure uploaded resumes contain text content.",
                "results": [],
                "total_results": 0
            }
        
        # Sort by score (highest first)
        results.sort(key=lambda x: x['match_score'], reverse=True)
        
        return {
            "status": "success",
            "query": req.query,
            "results": results,
            "total_results": len(results)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

# Check if Tesseract is available
TESSERACT_AVAILABLE = False
try:
    import pytesseract
    pytesseract.get_tesseract_version()
    TESSERACT_AVAILABLE = True
except:
    TESSERACT_AVAILABLE = False

# Initialize LayoutLMv3 parser if available
layout_parser = None
if LAYOUT_PARSER_AVAILABLE:
    try:
        layout_parser = LayoutLMv3Parser()
    except Exception as e:
        print(f"Warning: Could not initialize LayoutLMv3 parser: {e}")
        layout_parser = None

# Initialize text segmenter if available
text_segmenter = None
if TEXT_SEGMENTER_AVAILABLE:
    try:
        text_segmenter = TextSegmenter()
    except Exception as e:
        print(f"Warning: Could not initialize TextSegmenter: {e}")
        text_segmenter = None

def detect_file_type(file_content: bytes, filename: str = None) -> str:
    """Detect file type using file signature and extension"""
    # Check file signatures (magic bytes)
    if file_content.startswith(b'%PDF'):
        return "application/pdf"
    elif file_content.startswith(b'PK\x03\x04'):
        # Check if it's a DOCX (ZIP-based format)
        if filename and filename.lower().endswith('.docx'):
            return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        return "application/zip"
    elif file_content.startswith(b'\xff\xd8\xff'):
        return "image/jpeg"
    elif file_content.startswith(b'\x89PNG\r\n\x1a\n'):
        return "image/png"
    elif file_content.startswith(b'BM'):
        return "image/bmp"
    elif file_content.startswith(b'II*\x00') or file_content.startswith(b'MM\x00*'):
        return "image/tiff"
    
    # Fallback to extension-based detection
    if filename:
        ext = filename.lower().split('.')[-1]
        if ext == 'txt':
            return "text/plain"
        elif ext == 'pdf':
            return "application/pdf"
        elif ext == 'docx':
            return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        elif ext in ['jpg', 'jpeg']:
            return "image/jpeg"
        elif ext == 'png':
            return "image/png"
        elif ext == 'bmp':
            return "image/bmp"
        elif ext == 'tiff':
            return "image/tiff"
    
    # Try to decode as text
    try:
        file_content.decode('utf-8')
        return "text/plain"
    except UnicodeDecodeError:
        pass
    
    return "application/octet-stream"

def extract_text_from_pdf(file_content: bytes) -> str:
    """Extract text from PDF using pdfplumber"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        text = ""
        with pdfplumber.open(temp_file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        
        os.unlink(temp_file_path)
        return text.strip()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing PDF: {str(e)}")

def extract_text_from_docx(file_content: bytes) -> str:
    """Extract text from DOCX using python-docx"""
    try:
        doc = Document(io.BytesIO(file_content))
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text.strip()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing DOCX: {str(e)}")

def extract_text_from_txt(file_content: bytes) -> str:
    """Extract text from TXT file"""
    try:
        return file_content.decode('utf-8').strip()
    except UnicodeDecodeError:
        try:
            return file_content.decode('latin-1').strip()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Error processing TXT: {str(e)}")

def extract_text_from_image(file_content: bytes) -> str:
    """Extract text from image using OCR"""
    if not TESSERACT_AVAILABLE:
        raise HTTPException(
            status_code=500, 
            detail="OCR not available. Please install Tesseract: brew install tesseract (macOS) or apt-get install tesseract-ocr (Ubuntu)"
        )
    
    try:
        # Convert bytes to numpy array
        nparr = np.frombuffer(file_content, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Could not decode image")
        
        # Preprocess image for OCR
        processed_img = preprocess_image_for_ocr(img)
        
        # Configure Tesseract parameters for better accuracy
        custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?@#$%&*()_+-=[]{}|;:,.<>?/ '
        
        # Extract text using OCR
        text = pytesseract.image_to_string(processed_img, config=custom_config)
        
        return text.strip()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image with OCR: {str(e)}")

def extract_text_from_scanned_pdf(file_content: bytes) -> str:
    """Extract text from scanned PDF using OCR"""
    if not TESSERACT_AVAILABLE:
        raise HTTPException(
            status_code=500, 
            detail="OCR not available. Please install Tesseract: brew install tesseract (macOS) or apt-get install tesseract-ocr (Ubuntu)"
        )
    
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        text = ""
        with pdfplumber.open(temp_file_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                # Convert PDF page to image
                page_image = page.to_image()
                if page_image:
                    # Convert PIL image to OpenCV format
                    pil_image = page_image.original
                    opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    
                    # Preprocess and extract text
                    processed_img = preprocess_image_for_ocr(opencv_image)
                    custom_config = r'--oem 3 --psm 6'
                    page_text = pytesseract.image_to_string(processed_img, config=custom_config)
                    
                    if page_text.strip():
                        text += page_text + "\n"
        
        os.unlink(temp_file_path)
        return text.strip()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing scanned PDF: {str(e)}")

def parse_with_layout_analysis(file_content: bytes, mime_type: str, filename: str = None) -> Dict[str, Any]:
    """
    Parse file with LayoutLMv3 for enhanced structure detection
    
    Args:
        file_content: File content as bytes
        mime_type: Detected MIME type
        filename: Original filename
        
    Returns:
        Dictionary with layout analysis results
    """
    if not layout_parser:
        return {
            'layout_available': False,
            'message': 'LayoutLMv3 parser not available'
        }
    
    try:
        if mime_type == "application/pdf":
            # Handle PDF files
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
                temp_file.write(file_content)
                temp_file_path = temp_file.name
            
            try:
                result = layout_parser.parse_resume_pdf(temp_file_path)
                result['layout_available'] = True
                return result
            finally:
                os.unlink(temp_file_path)
                
        elif mime_type in ["image/jpeg", "image/jpg", "image/png", "image/bmp", "image/tiff"]:
            # Handle image files
            nparr = np.frombuffer(file_content, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise ValueError("Could not decode image")
            
            result = layout_parser.parse_resume_image(img, use_ocr=TESSERACT_AVAILABLE)
            result['layout_available'] = True
            return result
            
        else:
            # For text-based files, return basic structure
            if mime_type == "text/plain":
                text = extract_text_from_txt(file_content)
            elif mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                text = extract_text_from_docx(file_content)
            else:
                text = ""
            
            return {
                'layout_available': True,
                'ordered_text': text,
                'sections': [{'name': 'content', 'content': text, 'bbox': [0, 0, 100, 100], 'confidence': 1.0}],
                'text_blocks': [{'text': text, 'bbox': [0, 0, 100, 100], 'confidence': 1.0, 'section_type': 'content'}],
                'layout_analysis': {'total_blocks': 1, 'detected_sections': 1, 'avg_confidence': 1.0}
            }
            
    except Exception as e:
        return {
            'layout_available': False,
            'error': str(e),
            'message': 'Layout analysis failed, falling back to basic extraction'
        }

def segment_text_with_spacy(text: str) -> Dict[str, Any]:
    """
    Segment text using spaCy for structured section extraction
    
    Args:
        text: Raw text to segment
        
    Returns:
        Dictionary with segmented sections and entities
    """
    if not text_segmenter:
        return {
            'segmentation_available': False,
            'message': 'Text segmenter not available'
        }
    
    try:
        # Perform text segmentation
        segmented_result = text_segmenter.segment_resume(text)
        
        # Extract additional contact information
        contact_info = text_segmenter.extract_contact_info(text)
        
        # Extract dates
        dates = text_segmenter.extract_dates(text)
        
        # Get segmentation statistics
        stats = text_segmenter.get_segmentation_stats(text)
        
        # Prepare the result
        result = {
            'segmentation_available': True,
            'personal_info': segmented_result.get('personal_info', ''),
            'work_experience': segmented_result.get('work_experience', ''),
            'education': segmented_result.get('education', ''),
            'skills': segmented_result.get('skills', ''),
            'certifications': segmented_result.get('certifications', ''),
            'achievements': segmented_result.get('achievements', ''),
            'summary': segmented_result.get('summary', ''),
            'contact_info': contact_info,
            'dates': dates,
            'entities': segmented_result.get('entities', {}),
            'segmentation_stats': stats
        }
        
        return result
        
    except Exception as e:
        return {
            'segmentation_available': False,
            'error': str(e),
            'message': 'Text segmentation failed'
        }

def prepare_image_for_ocr(file_content: bytes) -> bytes:
    """Prepare image for OCR using OpenCV"""
    try:
        # Convert bytes to numpy array
        nparr = np.frombuffer(file_content, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Could not decode image")
        
        # Preprocess image
        processed_img = preprocess_image_for_ocr(img)
        
        # Convert back to bytes
        _, buffer = cv2.imencode('.png', processed_img)
        return buffer.tobytes()
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

def preprocess_image_for_ocr(image: np.ndarray) -> np.ndarray:
    """Preprocess image for OCR using OpenCV"""
    try:
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply noise reduction
        denoised = cv2.fastNlMeansDenoising(gray)
        
        # Apply deskewing
        deskewed = deskew_image(denoised)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            deskewed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Apply morphological operations to clean up
        kernel = np.ones((1, 1), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Apply additional noise removal
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    except Exception:
        return image

def deskew_image(image: np.ndarray) -> np.ndarray:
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

def is_scanned_pdf(file_content: bytes) -> bool:
    """Check if PDF is scanned (image-based) by attempting text extraction"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        text = ""
        with pdfplumber.open(temp_file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
        
        os.unlink(temp_file_path)
        
        # If very little text is extracted, it's likely scanned
        return len(text.strip()) < 100
    except:
        # If text extraction fails, assume it's scanned
        return True

@app.post("/process-resume/", response_model=Dict[str, Any])
async def process_resume(file: UploadFile = File(...)):
    """
    Process resume file using ONLY ChatGPT for intelligent parsing
    """
    # Validate file size (50MB limit)
    if file.size and file.size > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 50MB")
    
    # Read file content
    file_content = await file.read()
    
    # Detect file type
    mime_type = detect_file_type(file_content, file.filename)
    
    result = {
        "filename": file.filename,
        "mime_type": mime_type,
        "file_size": len(file_content),
        "raw_text": "",
        "chatgpt_analysis": None
    }
    
    try:
        # Extract raw text based on file type
        if mime_type == "application/pdf":
            if is_scanned_pdf(file_content):
                if TESSERACT_AVAILABLE:
                    result["raw_text"] = extract_text_from_scanned_pdf(file_content)
                else:
                    result["raw_text"] = "Scanned PDF detected. OCR processing required but Tesseract not available."
            else:
                result["raw_text"] = extract_text_from_pdf(file_content)
                
        elif mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            result["raw_text"] = extract_text_from_docx(file_content)
            
        elif mime_type == "text/plain":
            result["raw_text"] = extract_text_from_txt(file_content)
            
        elif mime_type in ["image/jpeg", "image/jpg", "image/png", "image/bmp", "image/tiff"]:
            if TESSERACT_AVAILABLE:
                result["raw_text"] = extract_text_from_image(file_content)
            else:
                result["raw_text"] = "Image file detected. OCR processing required but Tesseract not available."
                
        else:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {mime_type}. Supported types: PDF, DOCX, TXT, JPG, PNG"
            )
        
        # Use ONLY ChatGPT for parsing if we have text
        if result["raw_text"] and len(result["raw_text"].strip()) > 10:
            chatgpt_result = parse_with_chatgpt(result["raw_text"])
            result["chatgpt_analysis"] = chatgpt_result
        else:
            result["chatgpt_analysis"] = {
                "chatgpt_parsing_available": False,
                "message": "No text extracted from file"
            }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")
    
    return result

@app.get("/")
async def root():
    try:
        with open("frontend/index.html", "r") as f:
            html_content = f.read()
        return HTMLResponse(html_content)
    except FileNotFoundError:
        return {"error": "Frontend file not found"}

@app.get("/debug")
async def debug_test():
    try:
        with open("debug_test.html", "r") as f:
            html_content = f.read()
        return HTMLResponse(html_content)
    except FileNotFoundError:
        return {"error": "Debug file not found"}

@app.get("/api")
async def api_info():
    return {
        "message": "Resume Processing API with Layout Analysis & Text Segmentation", 
        "version": "3.0.0",
        "ocr_available": TESSERACT_AVAILABLE,
        "layout_parser_available": LAYOUT_PARSER_AVAILABLE and layout_parser is not None,
        "text_segmenter_available": TEXT_SEGMENTER_AVAILABLE and text_segmenter is not None
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "ocr_available": TESSERACT_AVAILABLE,
        "layout_parser_available": LAYOUT_PARSER_AVAILABLE and layout_parser is not None,
        "text_segmenter_available": TEXT_SEGMENTER_AVAILABLE and text_segmenter is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 