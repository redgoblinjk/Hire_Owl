#!/usr/bin/env python3
"""
Create a test PDF for testing PDF parsing capabilities
"""

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

def create_test_pdf():
    """Create a test PDF with resume content"""
    
    # Create the PDF document
    doc = SimpleDocTemplate("test_resume.pdf", pagesize=letter)
    styles = getSampleStyleSheet()
    
    # Create custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=12,
        alignment=1  # Center alignment
    )
    
    section_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=6,
        spaceBefore=12
    )
    
    # Content for the PDF
    content = []
    
    # Title
    content.append(Paragraph("JOHN DOE", title_style))
    content.append(Paragraph("Software Engineer", styles['Normal']))
    content.append(Paragraph("john.doe@email.com | (555) 123-4567 | linkedin.com/in/johndoe", styles['Normal']))
    content.append(Spacer(1, 12))
    
    # Summary
    content.append(Paragraph("SUMMARY", section_style))
    content.append(Paragraph("Experienced software engineer with 5+ years developing web applications using Python, JavaScript, and React.", styles['Normal']))
    content.append(Spacer(1, 12))
    
    # Work Experience
    content.append(Paragraph("WORK EXPERIENCE", section_style))
    content.append(Paragraph("Senior Software Engineer | Tech Company | 2020-2023", styles['Normal']))
    content.append(Paragraph("• Developed REST APIs using FastAPI and Django", styles['Normal']))
    content.append(Paragraph("• Led team of 3 developers on major project", styles['Normal']))
    content.append(Paragraph("• Improved application performance by 40%", styles['Normal']))
    content.append(Spacer(1, 6))
    content.append(Paragraph("Software Engineer | Startup Inc | 2018-2020", styles['Normal']))
    content.append(Paragraph("• Built full-stack web applications", styles['Normal']))
    content.append(Paragraph("• Worked with React, Node.js, and PostgreSQL", styles['Normal']))
    content.append(Paragraph("• Collaborated with cross-functional teams", styles['Normal']))
    content.append(Spacer(1, 12))
    
    # Education
    content.append(Paragraph("EDUCATION", section_style))
    content.append(Paragraph("Bachelor of Science in Computer Science", styles['Normal']))
    content.append(Paragraph("University of Technology | 2014-2018", styles['Normal']))
    content.append(Spacer(1, 12))
    
    # Skills
    content.append(Paragraph("SKILLS", section_style))
    content.append(Paragraph("Programming: Python, JavaScript, React, Node.js, SQL", styles['Normal']))
    content.append(Paragraph("Tools: Git, Docker, AWS, Jenkins", styles['Normal']))
    content.append(Paragraph("Languages: English (Native), Spanish (Intermediate)", styles['Normal']))
    content.append(Spacer(1, 12))
    
    # Certifications
    content.append(Paragraph("CERTIFICATIONS", section_style))
    content.append(Paragraph("AWS Certified Developer Associate | 2022", styles['Normal']))
    content.append(Paragraph("Google Cloud Professional Developer | 2021", styles['Normal']))
    content.append(Spacer(1, 12))
    
    # Achievements
    content.append(Paragraph("ACHIEVEMENTS", section_style))
    content.append(Paragraph("• Led successful migration of legacy system to microservices", styles['Normal']))
    content.append(Paragraph("• Received \"Employee of the Year\" award in 2022", styles['Normal']))
    content.append(Paragraph("• Published 3 technical articles on Medium", styles['Normal']))
    
    # Build the PDF
    doc.build(content)
    print("✅ Test PDF created: test_resume.pdf")

if __name__ == "__main__":
    create_test_pdf() 