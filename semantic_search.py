import re
import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from collections import defaultdict
import json
import os

# Try to import OpenAI
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

@dataclass
class SkillMatch:
    skill: str
    confidence: float
    context: str
    category: str
    synonyms: List[str]

class SemanticSkillSearcher:
    def __init__(self, openai_api_key: str = None):
        """Initialize the semantic skill searcher with ChatGPT integration"""
        
        # Set up OpenAI
        self.openai_api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        if self.openai_api_key and OPENAI_AVAILABLE:
            self.client = OpenAI(api_key=self.openai_api_key)
            self.chatgpt_available = True
        else:
            self.chatgpt_available = False
            print("Warning: OpenAI API key not found or OpenAI not available. Using fallback skill matching.")
        
        # Fallback skill categories (used when ChatGPT is not available)
        self.skill_categories = {
            "programming_languages": {
                "python": ["python", "python3", "py", "django", "flask", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch"],
                "javascript": ["javascript", "js", "node.js", "react", "angular", "vue", "typescript", "es6", "jquery"],
                "java": ["java", "spring", "hibernate", "maven", "gradle", "junit", "android"],
                "c++": ["c++", "cpp", "stl", "boost", "qt", "opencv"],
                "c#": ["c#", "csharp", ".net", "asp.net", "linq", "entity framework"],
                "sql": ["sql", "mysql", "postgresql", "oracle", "sqlite", "mongodb", "nosql"],
                "r": ["r", "rstudio", "ggplot2", "dplyr", "shiny", "rmarkdown"],
                "matlab": ["matlab", "simulink", "matlab scripts"],
                "go": ["go", "golang", "goroutines", "channels"],
                "rust": ["rust", "cargo", "rustc"],
                "scala": ["scala", "spark", "akka", "play framework"],
                "php": ["php", "laravel", "wordpress", "symfony"],
                "swift": ["swift", "ios", "xcode", "cocoa", "swiftui"],
                "kotlin": ["kotlin", "android", "spring boot"],
                "ruby": ["ruby", "rails", "ruby on rails", "gem", "bundler"]
            },
            "frameworks_libraries": {
                "react": ["react", "react.js", "reactjs", "jsx", "hooks", "redux", "context api"],
                "angular": ["angular", "angularjs", "typescript", "rxjs", "ngrx"],
                "vue": ["vue", "vue.js", "vuejs", "vuex", "nuxt"],
                "django": ["django", "djangorest", "django orm", "django admin"],
                "flask": ["flask", "flask-restful", "jinja2", "werkzeug"],
                "spring": ["spring", "spring boot", "spring mvc", "spring security"],
                "express": ["express", "express.js", "node express", "middleware"],
                "laravel": ["laravel", "php laravel", "eloquent", "artisan"],
                "rails": ["rails", "ruby on rails", "activerecord", "rake"],
                "asp.net": ["asp.net", "asp.net core", "entity framework", "linq"],
                "tensorflow": ["tensorflow", "tf", "keras", "deep learning"],
                "pytorch": ["pytorch", "torch", "neural networks", "deep learning"],
                "scikit-learn": ["scikit-learn", "sklearn", "machine learning", "ml"],
                "pandas": ["pandas", "dataframe", "data analysis", "data manipulation"],
                "numpy": ["numpy", "numerical computing", "array operations"],
                "opencv": ["opencv", "computer vision", "image processing"],
                "spark": ["spark", "apache spark", "big data", "distributed computing"],
                "hadoop": ["hadoop", "hdfs", "mapreduce", "big data"],
                "kubernetes": ["kubernetes", "k8s", "container orchestration", "docker"],
                "docker": ["docker", "containers", "docker-compose", "microservices"]
            },
            "databases": {
                "mysql": ["mysql", "mariadb", "relational database", "sql"],
                "postgresql": ["postgresql", "postgres", "postgis", "relational database"],
                "mongodb": ["mongodb", "nosql", "document database", "bson"],
                "redis": ["redis", "cache", "in-memory database", "key-value store"],
                "oracle": ["oracle", "oracle database", "pl/sql", "enterprise database"],
                "sqlite": ["sqlite", "embedded database", "lightweight database"],
                "elasticsearch": ["elasticsearch", "search engine", "logstash", "kibana"],
                "cassandra": ["cassandra", "nosql", "distributed database", "apache cassandra"],
                "dynamodb": ["dynamodb", "aws", "nosql", "serverless database"]
            },
            "cloud_platforms": {
                "aws": ["aws", "amazon web services", "ec2", "s3", "lambda", "rds", "cloudformation"],
                "azure": ["azure", "microsoft azure", "azure functions", "azure sql", "azure devops"],
                "gcp": ["gcp", "google cloud platform", "compute engine", "cloud storage", "bigquery"],
                "heroku": ["heroku", "paas", "platform as a service", "deployment"],
                "digitalocean": ["digitalocean", "droplets", "kubernetes", "managed databases"],
                "firebase": ["firebase", "google firebase", "realtime database", "authentication"],
                "vercel": ["vercel", "serverless", "deployment", "next.js hosting"]
            },
            "devops_tools": {
                "git": ["git", "github", "gitlab", "bitbucket", "version control", "gitflow"],
                "jenkins": ["jenkins", "ci/cd", "continuous integration", "pipeline"],
                "docker": ["docker", "containers", "docker-compose", "containerization"],
                "kubernetes": ["kubernetes", "k8s", "orchestration", "microservices"],
                "terraform": ["terraform", "infrastructure as code", "iac", "provisioning"],
                "ansible": ["ansible", "configuration management", "automation", "playbooks"],
                "prometheus": ["prometheus", "monitoring", "metrics", "grafana"],
                "grafana": ["grafana", "visualization", "dashboards", "monitoring"],
                "elk": ["elk", "elasticsearch", "logstash", "kibana", "logging"],
                "splunk": ["splunk", "log analysis", "monitoring", "security"]
            },
            "data_science": {
                "machine learning": ["machine learning", "ml", "supervised learning", "unsupervised learning"],
                "deep learning": ["deep learning", "neural networks", "cnn", "rnn", "lstm"],
                "data analysis": ["data analysis", "statistical analysis", "exploratory data analysis", "eda"],
                "data visualization": ["data visualization", "matplotlib", "seaborn", "plotly", "tableau"],
                "statistics": ["statistics", "hypothesis testing", "regression", "classification"],
                "nlp": ["nlp", "natural language processing", "text mining", "sentiment analysis"],
                "computer vision": ["computer vision", "image processing", "object detection", "image recognition"],
                "big data": ["big data", "hadoop", "spark", "distributed computing"],
                "etl": ["etl", "extract transform load", "data pipeline", "data engineering"],
                "predictive modeling": ["predictive modeling", "forecasting", "time series", "regression"]
            },
            "design_tools": {
                "adobe creative suite": ["adobe creative suite", "photoshop", "illustrator", "indesign", "xd"],
                "figma": ["figma", "ui/ux design", "prototyping", "design system"],
                "sketch": ["sketch", "ui design", "mac design tool", "prototyping"],
                "invision": ["invision", "prototyping", "design collaboration", "user testing"],
                "canva": ["canva", "graphic design", "social media design", "marketing materials"],
                "blender": ["blender", "3d modeling", "animation", "rendering"],
                "autocad": ["autocad", "cad", "technical drawing", "engineering design"],
                "solidworks": ["solidworks", "3d cad", "mechanical design", "engineering"]
            },
            "project_management": {
                "agile": ["agile", "scrum", "kanban", "sprint planning", "retrospectives"],
                "scrum": ["scrum", "sprint", "product owner", "scrum master", "daily standup"],
                "jira": ["jira", "project management", "issue tracking", "agile boards"],
                "confluence": ["confluence", "documentation", "knowledge management", "collaboration"],
                "trello": ["trello", "kanban boards", "task management", "project tracking"],
                "asana": ["asana", "project management", "task tracking", "team collaboration"],
                "monday.com": ["monday.com", "project management", "workflow automation", "team collaboration"],
                "notion": ["notion", "documentation", "knowledge base", "project management"]
            },
            "creative_arts": {
                "photography": ["photography", "photo", "photographer", "camera", "digital photography", "portrait photography", "landscape photography", "photo editing", "lightroom", "photoshop"],
                "dance": ["dance", "dancing", "ballet", "contemporary dance", "jazz dance", "hip hop", "choreography", "dance performance", "dance instructor", "dance teacher"],
                "ballet": ["ballet", "classical ballet", "ballet dancer", "ballet performance", "ballet training", "pointe", "ballet technique"],
                "music": ["music", "musical instrument", "piano", "guitar", "violin", "singing", "vocal", "music composition", "music production"],
                "art": ["art", "drawing", "painting", "sketching", "illustration", "digital art", "fine arts", "artistic", "creative"],
                "design": ["design", "graphic design", "visual design", "creative design", "artistic design", "design thinking"],
                "writing": ["writing", "creative writing", "content writing", "blogging", "copywriting", "technical writing", "storytelling"],
                "video": ["video", "video editing", "videography", "video production", "filmmaking", "video creation"]
            },
            "languages": {
                "english": ["english", "fluent english", "native english", "english speaking", "english writing"],
                "spanish": ["spanish", "español", "fluent spanish", "spanish speaking", "spanish writing"],
                "french": ["french", "français", "fluent french", "french speaking", "french writing"],
                "german": ["german", "deutsch", "fluent german", "german speaking", "german writing"],
                "chinese": ["chinese", "mandarin", "cantonese", "fluent chinese", "chinese speaking"],
                "japanese": ["japanese", "nihongo", "fluent japanese", "japanese speaking"],
                "korean": ["korean", "hangul", "fluent korean", "korean speaking"],
                "arabic": ["arabic", "arabic speaking", "fluent arabic"],
                "hindi": ["hindi", "hindi speaking", "fluent hindi"],
                "portuguese": ["portuguese", "português", "fluent portuguese", "portuguese speaking"]
            },
            "soft_skills": {
                "leadership": ["leadership", "team leadership", "leading teams", "management", "supervision"],
                "communication": ["communication", "verbal communication", "written communication", "public speaking", "presentation skills"],
                "teamwork": ["teamwork", "collaboration", "team player", "working with others", "group work"],
                "problem solving": ["problem solving", "analytical thinking", "critical thinking", "troubleshooting", "decision making"],
                "time management": ["time management", "organization", "planning", "prioritization", "deadline management"],
                "adaptability": ["adaptability", "flexibility", "learning quickly", "change management", "resilience"],
                "creativity": ["creativity", "creative thinking", "innovation", "out-of-the-box thinking", "artistic"],
                "customer service": ["customer service", "client relations", "customer support", "help desk", "customer care"],
                "mentoring": ["mentoring", "coaching", "teaching", "training", "knowledge sharing"],
                "volunteering": ["volunteering", "community service", "charity work", "non-profit", "social work"]
            },
            "sports_activities": {
                "yoga": ["yoga", "meditation", "mindfulness", "wellness", "fitness"],
                "running": ["running", "jogging", "marathon", "fitness", "cardio"],
                "swimming": ["swimming", "aquatics", "water sports", "fitness"],
                "cycling": ["cycling", "biking", "road cycling", "mountain biking"],
                "gym": ["gym", "weight training", "strength training", "fitness", "workout"],
                "tennis": ["tennis", "racket sports", "sports", "athletics"],
                "basketball": ["basketball", "team sports", "sports", "athletics"],
                "soccer": ["soccer", "football", "team sports", "sports", "athletics"]
            },
            "marketing_communications": {
                "social media": ["social media", "social media marketing", "social media management", "social platforms", "social networking", "facebook", "instagram", "twitter", "linkedin", "tiktok", "youtube"],
                "digital marketing": ["digital marketing", "online marketing", "internet marketing", "web marketing", "e-marketing"],
                "content marketing": ["content marketing", "content creation", "content strategy", "blogging", "copywriting"],
                "email marketing": ["email marketing", "email campaigns", "newsletter", "email automation"],
                "seo": ["seo", "search engine optimization", "organic search", "keyword optimization"],
                "ppc": ["ppc", "pay-per-click", "google ads", "advertising", "paid search"],
                "branding": ["branding", "brand management", "brand strategy", "brand identity", "brand development"],
                "public relations": ["public relations", "pr", "media relations", "press releases", "communications"]
            }
        }
        
        # Create skill embeddings (simplified semantic representation)
        self.skill_embeddings = self._create_skill_embeddings()
        
        # Common skill synonyms and related terms
        self.skill_synonyms = {
            "programming": ["coding", "development", "software development", "programming languages"],
            "frontend": ["front-end", "client-side", "ui development", "web development"],
            "backend": ["back-end", "server-side", "api development", "server development"],
            "fullstack": ["full-stack", "full stack", "end-to-end development", "full stack development"],
            "database": ["db", "databases", "data storage", "data management"],
            "cloud": ["cloud computing", "cloud platforms", "cloud services", "cloud infrastructure"],
            "devops": ["development operations", "ci/cd", "continuous integration", "continuous deployment"],
            "data science": ["data analytics", "data analysis", "machine learning", "ai"],
            "ui/ux": ["user interface", "user experience", "design", "interaction design"],
            "mobile": ["mobile development", "ios", "android", "mobile apps"],
            "web": ["web development", "web applications", "web technologies", "internet technologies"],
            "creative": ["artistic", "creative arts", "design", "photography", "dance", "music", "art"],
            "photography": ["photo", "photographer", "camera", "digital photography", "photo editing"],
            "social media": ["social media", "social media marketing", "social media management", "social platforms", "social networking", "facebook", "instagram", "twitter", "linkedin", "tiktok", "youtube", "social"],
            "dance": ["dancing", "ballet", "choreography", "dance performance", "dance instructor"],
            "ballet": ["classical ballet", "ballet dancer", "ballet performance", "ballet training"],
            "languages": ["language skills", "bilingual", "multilingual", "fluent", "speaking", "writing"],
            "soft skills": ["interpersonal skills", "people skills", "communication", "leadership", "teamwork"],
            "sports": ["athletics", "fitness", "physical activities", "exercise", "workout"],
            "volunteering": ["community service", "charity work", "non-profit", "social work", "helping others"]
        }

    def _create_skill_embeddings(self) -> Dict[str, List[float]]:
        """Create simplified semantic embeddings for skills"""
        embeddings = {}
        
        # Create embeddings based on skill categories and relationships
        for category, skills in self.skill_categories.items():
            for skill, synonyms in skills.items():
                # Create a simple embedding based on category and skill characteristics
                embedding = self._create_skill_vector(skill, category, synonyms)
                embeddings[skill] = embedding
                
                # Add embeddings for synonyms
                for synonym in synonyms:
                    if synonym != skill:
                        embeddings[synonym] = embedding
        
        return embeddings

    def _create_skill_vector(self, skill: str, category: str, synonyms: List[str]) -> List[float]:
        """Create a simplified semantic vector for a skill"""
        # This is a simplified approach - in production you'd use proper embeddings
        vector = [0.0] * 50  # 50-dimensional vector
        
        # Category encoding
        category_hash = hash(category) % 10
        vector[category_hash] = 1.0
        
        # Skill name characteristics
        skill_lower = skill.lower()
        if "python" in skill_lower:
            vector[10] = 1.0
        elif "java" in skill_lower:
            vector[11] = 1.0
        elif "javascript" in skill_lower:
            vector[12] = 1.0
        elif "sql" in skill_lower:
            vector[13] = 1.0
        elif "react" in skill_lower:
            vector[14] = 1.0
        elif "docker" in skill_lower:
            vector[15] = 1.0
        elif "aws" in skill_lower:
            vector[16] = 1.0
        elif "machine learning" in skill_lower:
            vector[17] = 1.0
        elif "data" in skill_lower:
            vector[18] = 1.0
        elif "cloud" in skill_lower:
            vector[19] = 1.0
        
        # Synonym count influence
        vector[20] = min(len(synonyms) / 10.0, 1.0)
        
        # Skill complexity (based on category)
        complexity_map = {
            "programming_languages": 0.9,
            "frameworks_libraries": 0.8,
            "databases": 0.7,
            "cloud_platforms": 0.8,
            "devops_tools": 0.8,
            "data_science": 0.9,
            "design_tools": 0.6,
            "project_management": 0.5,
            "creative_arts": 0.7,
            "languages": 0.6,
            "soft_skills": 0.5,
            "sports_activities": 0.4
        }
        vector[21] = complexity_map.get(category, 0.5)
        
        # Popularity score (simplified)
        popular_skills = ["python", "javascript", "java", "sql", "react", "docker", "aws"]
        vector[22] = 1.0 if skill.lower() in popular_skills else 0.3
        
        return vector

    def search_skills(self, query: str, resume_text: str, top_k: int = 10) -> List[SkillMatch]:
        """Search for skills in resume text using ChatGPT for intelligent matching"""
        if self.chatgpt_available:
            return self._search_with_chatgpt(query, resume_text, top_k)
        else:
            return self._search_with_fallback(query, resume_text, top_k)
    
    def _search_with_chatgpt(self, query: str, resume_text: str, top_k: int) -> List[SkillMatch]:
        """Use ChatGPT to intelligently search for skills"""
        try:
            # Create the prompt for ChatGPT with focus on implicit skills and strict relevance
            prompt = f"""
            I have a resume text and I want to search for ALL instances and mentions related to "{query}". 
            
            Resume text:
            {resume_text}
            
            CRITICAL REQUIREMENTS:
            1. Only match "{query}" if it is DIRECTLY and CLEARLY related to the search term
            2. Do NOT match partial words (e.g., if searching "insurance", do NOT match "BASIS Independent" or other words containing those letters)
            3. Do NOT match if "{query}" only appears in contact information, addresses, or personal details
            4. For implicit matches, the connection must be STRONG and OBVIOUS
            
            For example, if searching for "insurance":
            - ✅ Match: "insurance agent", "insurance sales", "worked in insurance industry", "insurance claims", "life insurance"
            - ❌ Do NOT match: "BASIS Independent" (contains "in" but not about insurance), contact addresses, random text
            
            If searching for "leadership":
            - ✅ Explicit: "leadership", "lead", "leader", "managed team"
            - ✅ Implicit: "led a team of 5", "supervised developers", "mentored junior engineers", "directed project"
            - ❌ Do NOT match: "collaborated" (too weak), "worked with others" (not leadership)
            
            If searching for "problem-solving":
            - ✅ Explicit: "problem-solving", "solved problems", "troubleshooting"
            - ✅ Implicit: "improved performance by 40%", "reduced errors by 50%", "optimized system", "fixed critical bugs"
            - ❌ Do NOT match: "worked on projects" (too vague)
            
            Please analyze the resume and find ONLY STRICTLY RELEVANT occurrences related to "{query}". This includes:
            1. Exact word matches of "{query}" (case-insensitive, whole words only - not partial matches)
            2. Direct synonyms and variations of "{query}" that are clearly related
            3. Strong implicit demonstrations where the connection is obvious and clear
            4. Skills in the same category ONLY if the connection is direct and clear
            
            IMPORTANT STRICT RULES:
            - DO NOT match if "{query}" is part of another word (e.g., "BASIS" does not contain "insurance" as a skill)
            - DO NOT match contact information, addresses, phone numbers, emails, or personal details
            - DO NOT match if the connection is weak or requires significant interpretation
            - DO NOT match company names, school names, or addresses unless they directly relate to "{query}" as a skill/experience
            - For implicit matches, the demonstration must be STRONG and CLEAR - if you have to stretch to make the connection, don't include it
            - Only include professional skills, experiences, achievements, and responsibilities
            
            Return your response as a JSON array with this exact format:
            [
                {{
                    "skill": "exact term or strong implicit demonstration found",
                    "confidence": 0.95,
                    "context": "text around where this specific instance is mentioned or demonstrated (must actually contain or clearly demonstrate '{query}')",
                    "category": "skill category",
                    "synonyms": ["related term 1", "related term 2"]
                }}
            ]
            
            Confidence scoring:
            - 1.0: Exact word match of "{query}" in professional context
            - 0.9-0.95: Direct synonym or clear variation
            - 0.7-0.8: Strong implicit demonstration (clear connection)
            - Do NOT include matches below 0.7 confidence
            
            If you find more than {top_k} instances, include only the most relevant ones (prioritize explicit over implicit).
            
            If NO relevant matches are found, return an empty array: []
            
            Be STRICT - only include matches that are clearly and directly related to "{query}"!
            """
            
            # Call ChatGPT
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a skill extraction expert. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.3
            )
            
            # Parse the response
            content = response.choices[0].message.content.strip()
            
            # Extract JSON from the response
            json_start = content.find('[')
            json_end = content.rfind(']') + 1
            if json_start != -1 and json_end != -1:
                json_str = content[json_start:json_end]
                results = json.loads(json_str)
                
                # Convert to SkillMatch objects and deduplicate
                matches = []
                seen_contexts = set()
                
                for result in results:
                    context = result.get('context', '')
                    context_key = context[:50]  # Use first 50 chars as key
                    
                    # Skip if we've already seen this context
                    if context_key in seen_contexts:
                        continue
                    seen_contexts.add(context_key)
                    
                    match = SkillMatch(
                        skill=result.get('skill', ''),
                        confidence=result.get('confidence', 0.5),
                        context=context,
                        category=result.get('category', 'Other'),
                        synonyms=result.get('synonyms', [])
                    )
                    matches.append(match)
                
                return matches[:top_k]
            else:
                # Fallback if JSON parsing fails
                return self._search_with_fallback(query, resume_text, top_k)
                
        except Exception as e:
            print(f"ChatGPT search failed: {e}")
            return self._search_with_fallback(query, resume_text, top_k)
    
    def _search_with_fallback(self, query: str, resume_text: str, top_k: int) -> List[SkillMatch]:
        """Fallback search using the original method"""
        query_lower = query.lower().strip()
        text_lower = resume_text.lower()
        
        matches = []
        seen_contexts = set()  # Track seen contexts to avoid duplicates
        
        # First, find all exact instances of the query in the text
        import re
        query_pattern = re.escape(query_lower)
        exact_matches = list(re.finditer(query_pattern, text_lower))
        
        for i, match in enumerate(exact_matches):
            start, end = match.span()
            
            # Extract a smaller, more focused context around the match
            context_start = max(0, start - 50)
            context_end = min(len(resume_text), end + 50)
            context = resume_text[context_start:context_end].strip()
            
            # Clean up context
            context = re.sub(r'\s+', ' ', context)
            
            # More aggressive filtering - check if the match is actually in contact info
            if self._is_in_contact_section(resume_text, start):
                print(f"DEBUG: Excluding match at position {start} - in contact section")
                continue
            
            # Filter out contact information and personal details
            if self._is_contact_info_context(context):
                print(f"DEBUG: Excluding match at position {start} - contact info context")
                continue
            
            # Special hardcoded filter for founder in contact context
            if query_lower == 'founder' and self._contains_contact_info(context):
                print(f"DEBUG: Excluding founder match at position {start} - contains contact info")
                continue
            
            # Check if we've already seen this context
            context_key = context[:50]  # Use first 50 chars as key
            if context_key in seen_contexts:
                continue
            seen_contexts.add(context_key)
            
            match_obj = SkillMatch(
                skill=query,
                confidence=1.0,  # Exact match gets highest confidence
                context=context,
                category=self._find_skill_category(query),
                synonyms=self._get_skill_synonyms(query)
            )
            matches.append(match_obj)
        
        # Also check for related skills from our skill database
        resume_skills = self._extract_skills_from_text(resume_text)
        
        for skill, context in resume_skills.items():
            # Calculate semantic similarity
            similarity = self._calculate_semantic_similarity(query_lower, skill)
            
            if similarity > 0.3:  # Threshold for relevance
                # Find category
                category = self._find_skill_category(skill)
                
                # Get synonyms
                synonyms = self._get_skill_synonyms(skill)
                
                # Check if we've already seen this context
                context_key = context[:50]  # Use first 50 chars as key
                if context_key in seen_contexts:
                    continue
                seen_contexts.add(context_key)
                
                match = SkillMatch(
                    skill=skill,
                    confidence=similarity,
                    context=context,
                    category=category,
                    synonyms=synonyms
                )
                matches.append(match)
        
        # Sort by confidence and return top_k
        matches.sort(key=lambda x: x.confidence, reverse=True)
        return matches[:top_k]

    def _is_contact_info_context(self, context: str) -> bool:
        """Check if the context appears to be contact information rather than a skill"""
        context_lower = context.lower()
        
        # Contact information indicators
        contact_indicators = [
            'email', 'phone', 'address', 'linkedin', 'github', 'website', 'portfolio',
            'contact', 'location', 'city', 'state', 'zip', 'postal', 'country',
            '@', '.com', '.org', '.net', 'http', 'www', 'linkedin.com', 'github.com',
            'phone:', 'email:', 'address:', 'linkedin:', 'github:', 'website:',
            'tel:', 'mailto:', 'https://', 'http://'
        ]
        
        # Personal information indicators that shouldn't be treated as skills
        personal_indicators = [
            'name:', 'full name:', 'first name:', 'last name:', 'date of birth',
            'birth date', 'age:', 'gender:', 'nationality:', 'citizenship:',
            'marital status:', 'driver license:', 'passport:', 'ssn:',
            'social security', 'tax id:', 'employee id:', 'student id:'
        ]
        
        # Check if context contains contact or personal information indicators
        for indicator in contact_indicators + personal_indicators:
            if indicator in context_lower:
                return True
        
        # Special case: if "founder" appears in contact context, exclude it
        if 'founder' in context_lower:
            # Check if it's in a contact context
            contact_context_indicators = [
                'schedule an interview', 'phone', 'email', 'address', 'contact',
                'call me', 'reach me', 'get in touch', 'linkedin', 'github'
            ]
            for contact_indicator in contact_context_indicators:
                if contact_indicator in context_lower:
                    return True
        
        # Check for email patterns
        if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', context):
            return True
        
        # Check for phone number patterns
        if re.search(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\(\d{3}\)\s*\d{3}[-.\s]?\d{4}\b', context):
            return True
        
        # Check for URL patterns
        if re.search(r'https?://[^\s]+', context):
            return True
        
        return False

    def _is_in_contact_section(self, full_text: str, match_position: int) -> bool:
        """Check if a match position is within a contact information section"""
        # Look for contact section indicators before the match
        text_before = full_text[:match_position].lower()
        
        # Contact section headers and indicators
        contact_headers = [
            'contact information', 'contact info', 'contact details', 'personal information',
            'personal details', 'contact', 'address', 'phone', 'email', 'linkedin',
            'github', 'website', 'portfolio', 'location', 'residence', 'home address',
            'schedule an interview', 'call me', 'reach me', 'get in touch', 'founder'
        ]
        
        # Check if any contact header appears within 200 characters before the match
        for header in contact_headers:
            header_pos = text_before.rfind(header)
            if header_pos != -1 and (match_position - header_pos) < 200:
                return True
        
        # Check for email patterns near the match
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        email_matches = list(re.finditer(email_pattern, full_text[:match_position + 100]))
        if email_matches and (match_position - email_matches[-1].end()) < 100:
            return True
        
        # Check for phone patterns near the match
        phone_pattern = r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\(\d{3}\)\s*\d{3}[-.\s]?\d{4}\b'
        phone_matches = list(re.finditer(phone_pattern, full_text[:match_position + 100]))
        if phone_matches and (match_position - phone_matches[-1].end()) < 100:
            return True
        
        return False

    def _contains_contact_info(self, context: str) -> bool:
        """Check if context contains contact information"""
        context_lower = context.lower()
        
        # Contact information patterns
        contact_patterns = [
            'schedule an interview', 'phone', 'email', 'address', 'contact',
            'call me', 'reach me', 'get in touch', 'linkedin', 'github',
            '@', '.com', '.org', '.net', 'http', 'www'
        ]
        
        # Check for any contact pattern
        for pattern in contact_patterns:
            if pattern in context_lower:
                return True
        
        # Check for email pattern
        if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', context):
            return True
        
        # Check for phone pattern
        if re.search(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\(\d{3}\)\s*\d{3}[-.\s]?\d{4}\b', context):
            return True
        
        return False

    def _extract_skills_from_text(self, text: str) -> Dict[str, str]:
        """Extract potential skills from resume text with context"""
        skills = {}
        text_lower = text.lower()
        
        # Extract skills from all categories
        for category, category_skills in self.skill_categories.items():
            for skill, synonyms in category_skills.items():
                # Check for skill and its synonyms
                all_terms = [skill] + synonyms
                
                for term in all_terms:
                    if term.lower() in text_lower:
                        # Find context around the skill
                        context = self._extract_context(text, term)
                        skills[skill] = context
        
        # Extract skills from synonyms mapping
        for category, synonyms in self.skill_synonyms.items():
            if category.lower() in text_lower:
                context = self._extract_context(text, category)
                skills[category] = context
        
        return skills

    def _extract_context(self, text: str, skill: str, context_window: int = 100) -> str:
        """Extract context around a skill mention"""
        try:
            # Find the position of the skill in the text
            pos = text.lower().find(skill.lower())
            if pos == -1:
                return ""
            
            # Extract context window
            start = max(0, pos - context_window)
            end = min(len(text), pos + len(skill) + context_window)
            
            context = text[start:end].strip()
            
            # Clean up context
            context = re.sub(r'\s+', ' ', context)
            
            return context
        except:
            return ""

    def _calculate_semantic_similarity(self, query: str, skill: str) -> float:
        """Calculate semantic similarity between query and skill"""
        # Get embeddings
        query_embedding = self._create_query_embedding(query)
        skill_embedding = self.skill_embeddings.get(skill.lower(), [0.0] * 50)
        
        # Calculate cosine similarity
        similarity = self._cosine_similarity(query_embedding, skill_embedding)
        
        # Boost similarity for exact matches and partial matches
        if query.lower() == skill.lower():
            similarity = 1.0
        elif query.lower() in skill.lower() or skill.lower() in query.lower():
            similarity = max(similarity, 0.8)
        
        # Check synonyms
        for category_skills in self.skill_categories.values():
            for skill_name, synonyms in category_skills.items():
                if skill_name.lower() == skill.lower():
                    for synonym in synonyms:
                        if query.lower() in synonym.lower() or synonym.lower() in query.lower():
                            similarity = max(similarity, 0.7)
        
        return similarity

    def _create_query_embedding(self, query: str) -> List[float]:
        """Create embedding for search query"""
        vector = [0.0] * 50
        
        query_lower = query.lower()
        
        # Map query to skill characteristics
        if "python" in query_lower:
            vector[10] = 1.0
        elif "java" in query_lower:
            vector[11] = 1.0
        elif "javascript" in query_lower or "js" in query_lower:
            vector[12] = 1.0
        elif "sql" in query_lower or "database" in query_lower:
            vector[13] = 1.0
        elif "react" in query_lower:
            vector[14] = 1.0
        elif "docker" in query_lower or "container" in query_lower:
            vector[15] = 1.0
        elif "aws" in query_lower or "amazon" in query_lower:
            vector[16] = 1.0
        elif "machine learning" in query_lower or "ml" in query_lower:
            vector[17] = 1.0
        elif "data" in query_lower:
            vector[18] = 1.0
        elif "cloud" in query_lower:
            vector[19] = 1.0
        
        # Programming-related terms
        if any(term in query_lower for term in ["programming", "coding", "development", "software"]):
            vector[0] = 1.0
        
        # Frontend-related terms
        if any(term in query_lower for term in ["frontend", "front-end", "ui", "user interface", "client"]):
            vector[1] = 1.0
        
        # Backend-related terms
        if any(term in query_lower for term in ["backend", "back-end", "server", "api"]):
            vector[2] = 1.0
        
        # Creative arts terms
        if any(term in query_lower for term in ["photo", "photography", "dance", "ballet", "art", "creative", "music"]):
            vector[3] = 1.0
        
        # Language terms
        if any(term in query_lower for term in ["language", "speaking", "fluent", "bilingual", "multilingual"]):
            vector[4] = 1.0
        
        # Soft skills terms
        if any(term in query_lower for term in ["leadership", "communication", "teamwork", "problem solving", "volunteer"]):
            vector[5] = 1.0
        
        # Sports/activities terms
        if any(term in query_lower for term in ["sports", "fitness", "yoga", "running", "gym", "exercise"]):
            vector[6] = 1.0
        
        return vector

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        if not vec1 or not vec2:
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)

    def _find_skill_category(self, skill: str) -> str:
        """Find the category of a skill"""
        for category, skills in self.skill_categories.items():
            if skill.lower() in skills:
                return category.replace("_", " ").title()
        
        return "Other"

    def _get_skill_synonyms(self, skill: str) -> List[str]:
        """Get synonyms for a skill"""
        for category_skills in self.skill_categories.values():
            if skill.lower() in category_skills:
                return category_skills[skill.lower()]
        
        return []

    def get_skill_suggestions(self, partial_query: str) -> List[str]:
        """Get skill suggestions based on partial query using ChatGPT"""
        if self.chatgpt_available:
            return self._get_suggestions_with_chatgpt(partial_query)
        else:
            return self._get_suggestions_with_fallback(partial_query)
    
    def _get_suggestions_with_chatgpt(self, partial_query: str) -> List[str]:
        """Use ChatGPT to get intelligent skill suggestions"""
        try:
            prompt = f"""
            I'm typing "{partial_query}" in a skill search field. 
            Please suggest 10 relevant skills that start with or are related to "{partial_query}".
            
            Consider:
            - Technical skills (programming, tools, technologies)
            - Creative skills (art, design, photography, music)
            - Soft skills (leadership, communication, teamwork)
            - Languages
            - Sports and activities
            - Any other relevant skills
            
            Return only the skill names as a JSON array:
            ["skill1", "skill2", "skill3", ...]
            
            Make sure the suggestions are relevant and commonly found in resumes.
            """
            
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a skill suggestion expert. Always respond with valid JSON array."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.7
            )
            
            content = response.choices[0].message.content.strip()
            
            # Extract JSON array
            json_start = content.find('[')
            json_end = content.rfind(']') + 1
            if json_start != -1 and json_end != -1:
                json_str = content[json_start:json_end]
                suggestions = json.loads(json_str)
                return suggestions[:10]
            else:
                return self._get_suggestions_with_fallback(partial_query)
                
        except Exception as e:
            print(f"ChatGPT suggestions failed: {e}")
            return self._get_suggestions_with_fallback(partial_query)
    
    def _get_suggestions_with_fallback(self, partial_query: str) -> List[str]:
        """Fallback suggestions using the original method"""
        suggestions = []
        partial_lower = partial_query.lower()
        
        # Search through all skills
        for category_skills in self.skill_categories.values():
            for skill, synonyms in category_skills.items():
                if partial_lower in skill.lower():
                    suggestions.append(skill)
                else:
                    # Check synonyms
                    for synonym in synonyms:
                        if partial_lower in synonym.lower():
                            suggestions.append(skill)
                            break
        
        # Remove duplicates and return top suggestions
        return list(set(suggestions))[:10]

    def get_skill_categories(self) -> Dict[str, List[str]]:
        """Get all skill categories and their skills"""
        categories = {}
        for category, skills in self.skill_categories.items():
            categories[category.replace("_", " ").title()] = list(skills.keys())
        return categories 