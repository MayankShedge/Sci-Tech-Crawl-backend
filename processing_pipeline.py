
import requests
from bs4 import BeautifulSoup, Comment
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
import string
from pymongo import MongoClient
from transformers import pipeline
import spacy
import re
import hashlib
from datetime import datetime
import json
from readability import Document

# --- One-time Setup ---
print("Loading NLP models...")
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nlp = spacy.load("en_core_web_sm")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    print("Models loaded successfully.")
except Exception as e:
    print(f"Warning: Some models failed to load: {e}")

# --- ENHANCED CRAWLER OPTIMIZATION & QUALITY CONTROL ---

# Expanded and enhanced keyword list for better content matching
REQUIRED_KEYWORDS = [
    # Core AI/ML terms
    'ai', 'artificial intelligence', 'machine learning', 'ml', 'data science', 'deep learning',
    'neural networks', 'nlp', 'computer vision', 'pytorch', 'tensorflow', 'keras',
    
    # Cybersecurity terms
    'cybersecurity', 'security', 'encryption', 'threat', 'vulnerability', 'malware',
    'firewall', 'penetration testing', 'ethical hacking', 'zero-day', 'ransomware',
    
    # Technology & Computing
    'quantum', 'blockchain', 'cryptocurrency', 'cloud computing', 'docker', 'kubernetes',
    'microservices', 'api', 'database', 'distributed systems', 'devops',
    
    # Research & Academic terms
    'research', 'study', 'analysis', 'experiment', 'methodology', 'algorithm',
    'framework', 'model', 'system', 'architecture', 'implementation', 'evaluation',
    'benchmark', 'performance', 'optimization', 'scalability',
    
    # Scientific domains
    'robotics', 'biotech', 'biotechnology', 'science', 'tech', 'technology', 'innovation',
    'engineering', 'computing', 'development', 'neuroscience', 'genomics', 'space',
    'software', 'analytics', 'automation', 'digital', 'network', 'internet',
    
    # Quality indicators
    'tutorial', 'guide', 'documentation', 'best practices', 'review', 'survey',
    'overview', 'introduction', 'paper', 'journal', 'conference', 'arxiv', 'doi',
    'publication'
]

# Content quality thresholds
MINIMUM_CONTENT_LENGTH = 200
MINIMUM_QUALITY_SCORE = 45.0

# Global sets for duplicate detection
processed_content_hashes = set()
processed_urls = set()

# --- Enhanced Content Extraction ---

class EnhancedContentExtractor:
    def __init__(self):
        self.content_selectors = [
            'article', 'main', '[role="main"]', '.content', '.post-content', 
            '.article-content', '.entry-content', '.post-body', '.story-body',
            '.article-body', '.post', '.blog-post'
        ]
        
    def extract_structured_data(self, soup):
        """Extract JSON-LD and other structured data"""
        structured_data = {}
        
        # Extract JSON-LD
        json_ld_scripts = soup.find_all('script', type='application/ld+json')
        for script in json_ld_scripts:
            try:
                if script.string:
                    data = json.loads(script.string)
                    if isinstance(data, dict):
                        structured_data.update(data)
            except json.JSONDecodeError:
                continue
                
        return structured_data
    
    def extract_metadata(self, soup):
        """Extract title, description, and meta information"""
        metadata = {}
        
        # Title
        title_tag = soup.find('title')
        metadata['title'] = title_tag.get_text().strip() if title_tag else ''
        
        # Meta description
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc:
            metadata['description'] = meta_desc.get('content', '')
        
        # Meta keywords
        meta_keywords = soup.find('meta', attrs={'name': 'keywords'})
        if meta_keywords:
            metadata['keywords'] = meta_keywords.get('content', '')
            
        # Open Graph data
        og_title = soup.find('meta', property='og:title')
        if og_title:
            metadata['og_title'] = og_title.get('content', '')
            
        og_desc = soup.find('meta', property='og:description')
        if og_desc:
            metadata['og_description'] = og_desc.get('content', '')
            
        # Article published time
        time_selectors = ['time[datetime]', '[datetime]', '.published', '.date']
        for selector in time_selectors:
            time_elem = soup.select_one(selector)
            if time_elem:
                datetime_val = time_elem.get('datetime') or time_elem.get_text().strip()
                if datetime_val:
                    metadata['published_time'] = datetime_val
                    break
                    
        return metadata
    
    def clean_text(self, text):
        """Clean and normalize text content"""
        if not text:
            return ""
            
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        # Remove common unwanted patterns
        text = re.sub(r'Subscribe to.*?newsletter', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Follow us on.*?social', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Sign up.*?updates', '', text, flags=re.IGNORECASE)
        
        return text
    
    def extract_main_content(self, html_content):
        """Extract main content using multiple strategies"""
        main_text = ""
        
        # Strategy 1: Use readability library for better content extraction
        try:
            doc = Document(html_content)
            readable_content = doc.summary()
            if readable_content and len(readable_content.strip()) > 100:
                soup = BeautifulSoup(readable_content, 'html.parser')
                main_text = soup.get_text()
                main_text = self.clean_text(main_text)
        except Exception as e:
            print(f"Readability extraction failed: {e}")
            
        # Strategy 2: Manual extraction as fallback
        if not main_text or len(main_text.split()) < 50:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Remove unwanted elements
            unwanted_elements = [
                'script', 'style', 'nav', 'header', 'footer', 'aside', 'form',
                'advertisement', '.ad', '.ads', '.social-share', '.newsletter',
                '.sidebar', '.menu', '.navigation'
            ]
            
            for element in unwanted_elements:
                for tag in soup.select(element):
                    tag.decompose()
            
            # Remove comments
            for comment in soup(text=lambda text: isinstance(text, Comment)):
                comment.extract()
                
            # Try content selectors
            for selector in self.content_selectors:
                try:
                    content_elem = soup.select_one(selector)
                    if content_elem:
                        main_text = content_elem.get_text()
                        main_text = self.clean_text(main_text)
                        if len(main_text.split()) > 50:
                            break
                except:
                    continue
            else:
                # Fallback: extract from multiple elements
                text_elements = soup.find_all(['p', 'div', 'section', 'article'])
                texts = []
                for elem in text_elements:
                    elem_text = elem.get_text().strip()
                    if len(elem_text) > 20:  # Skip very short text snippets
                        texts.append(elem_text)
                main_text = ' '.join(texts)
                main_text = self.clean_text(main_text)
                
        return main_text

    def extract_comprehensive_content(self, url, html_content):
        """Extract all relevant content from a webpage"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        metadata = self.extract_metadata(soup)
        main_content = self.extract_main_content(html_content)
        structured_data = self.extract_structured_data(soup)
        
        # Extract headings for structure analysis
        headings = []
        for level in ['h1', 'h2', 'h3', 'h4']:
            for heading in soup.find_all(level):
                heading_text = heading.get_text().strip()
                if heading_text and len(heading_text) > 3:
                    headings.append(heading_text)
        
        return {
            'url': url,
            'metadata': metadata,
            'structured_data': structured_data,
            'main_content': main_content,
            'headings': headings,
            'content_length': len(main_content.split()) if main_content else 0
        }

# --- Advanced Quality Assessment ---

class ContentQualityAssessor:
    def __init__(self):
        # Technical complexity indicators
        self.technical_patterns = [
            r'\b(algorithm|implementation|framework|architecture)\b',
            r'\b(analysis|evaluation|benchmark|performance|optimization)\b',
            r'\b(methodology|approach|technique|strategy|solution)\b',
            r'\b(experiment|empirical|statistical|quantitative|qualitative)\b',
            r'\b(model|system|protocol|standard|specification)\b',
            r'\b(research|study|investigation|examination|survey)\b'
        ]
        
        self.academic_indicators = [
            r'\b(doi:|arxiv:|published|journal|conference|proceedings)\b',
            r'\b(citation|reference|bibliography|et\s+al\.)\b',
            r'\b(abstract|introduction|conclusion|methodology|results)\b',
            r'\b(figure|table|equation|formula|theorem|lemma)\b'
        ]
        
        self.code_patterns = [
            r'```[\w]*\n.*?\n```',  # Code blocks
            r'`[^`\n]+`',  # Inline code
            r'<code>.*?</code>',  # HTML code tags
            r'\b(function|class|import|return|if|else|for|while)\b'  # Code keywords
        ]

    def assess_technical_depth(self, content):
        """Assess the technical depth of content"""
        content_lower = content.lower()
        score = 0
        
        # Count technical indicators (0-40 points)
        for pattern in self.technical_patterns:
            matches = len(re.findall(pattern, content_lower, re.IGNORECASE))
            score += min(matches * 2, 8)  # Cap contribution per pattern
        
        score = min(score, 40)  # Cap technical patterns at 40
        
        # Academic/research indicators (0-30 points)
        academic_score = 0
        for pattern in self.academic_indicators:
            if re.search(pattern, content, re.IGNORECASE):
                academic_score += 6
        
        score += min(academic_score, 30)
        
        # Code snippets bonus (0-20 points)
        code_score = 0
        for pattern in self.code_patterns:
            matches = len(re.findall(pattern, content, re.DOTALL | re.IGNORECASE))
            code_score += min(matches * 5, 10)
        
        score += min(code_score, 20)
        
        # Mathematical notation (0-10 points)
        if re.search(r'[\$\\\(]\s*[a-zA-Z0-9\+\-\*/\^\{\}\_\s]+\s*[\$\\\)]', content):
            score += 10
            
        return min(score, 100)

    def calculate_keyword_diversity_score(self, content):
        """Calculate keyword diversity score"""
        content_lower = content.lower()
        unique_keywords = set()
        
        for keyword in REQUIRED_KEYWORDS:
            if keyword in content_lower:
                unique_keywords.add(keyword)
        
        # Score based on diversity (0-100)
        keyword_count = len(unique_keywords)
        if keyword_count >= 15:
            return 100
        elif keyword_count >= 10:
            return 80
        elif keyword_count >= 7:
            return 60
        elif keyword_count >= 5:
            return 40
        elif keyword_count >= 3:
            return 20
        else:
            return 0

    def assess_content_structure(self, content_data):
        """Assess content structure and organization"""
        score = 0
        
        # Word count scoring (0-30 points)
        word_count = content_data['content_length']
        if word_count >= 2000:
            score += 30
        elif word_count >= 1000:
            score += 25
        elif word_count >= 500:
            score += 20
        elif word_count >= 250:
            score += 15
        else:
            score += 5
            
        # Heading structure (0-25 points)
        headings = content_data.get('headings', [])
        if len(headings) >= 5:
            score += 25
        elif len(headings) >= 3:
            score += 20
        elif len(headings) >= 1:
            score += 15
        
        # Metadata quality (0-25 points)
        metadata = content_data.get('metadata', {})
        if len(metadata.get('description', '')) > 100:
            score += 15
        elif len(metadata.get('description', '')) > 50:
            score += 10
        
        if metadata.get('title', ''):
            score += 10
            
        # Structured data (0-20 points)
        if content_data.get('structured_data'):
            score += 20
            
        return min(score, 100)

    def assess_content_freshness(self, metadata):
        """Assess content freshness based on publication date"""
        published_time = metadata.get('published_time', '')
        
        if not published_time:
            return 50  # Neutral score if no date
            
        try:
            # Try to parse date in various formats
            date_patterns = [
                r'(\d{4})-(\d{1,2})-(\d{1,2})',
                r'(\d{1,2})/(\d{1,2})/(\d{4})',
                r'(\d{4})/(\d{1,2})/(\d{1,2})'
            ]
            
            pub_date = None
            for pattern in date_patterns:
                match = re.search(pattern, published_time)
                if match:
                    try:
                        if pattern == date_patterns[0]:  # YYYY-MM-DD
                            pub_date = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
                        elif pattern == date_patterns[1]:  # MM/DD/YYYY
                            pub_date = datetime(int(match.group(3)), int(match.group(1)), int(match.group(2)))
                        else:  # YYYY/MM/DD
                            pub_date = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
                        break
                    except ValueError:
                        continue
            
            if not pub_date:
                return 50
                
            days_old = (datetime.now() - pub_date).days
            
            if days_old <= 30:
                return 100
            elif days_old <= 90:
                return 85
            elif days_old <= 180:
                return 70
            elif days_old <= 365:
                return 55
            elif days_old <= 1095:  # 3 years
                return 35
            else:
                return 15
                
        except Exception:
            return 50

    def calculate_comprehensive_quality_score(self, content_data):
        """Calculate comprehensive quality score with weighted factors"""
        content = content_data['main_content']
        
        if not content or len(content.split()) < MINIMUM_CONTENT_LENGTH:
            return 0, {"reason": "Content too short or missing"}
        
        scores = {}
        
        # 1. Technical Depth (30% weight)
        scores['technical_depth'] = self.assess_technical_depth(content)
        
        # 2. Keyword Diversity (25% weight)  
        scores['keyword_diversity'] = self.calculate_keyword_diversity_score(content)
        
        # 3. Content Structure (20% weight)
        scores['content_structure'] = self.assess_content_structure(content_data)
        
        # 4. Content Freshness (15% weight)
        scores['freshness'] = self.assess_content_freshness(content_data['metadata'])
        
        # 5. Content Length Bonus (10% weight)
        word_count = len(content.split())
        if word_count >= 1500:
            scores['length_bonus'] = 100
        elif word_count >= 800:
            scores['length_bonus'] = 80
        elif word_count >= 400:
            scores['length_bonus'] = 60
        else:
            scores['length_bonus'] = 30
        
        # Calculate weighted final score
        weights = {
            'technical_depth': 0.30,
            'keyword_diversity': 0.25,
            'content_structure': 0.20,
            'freshness': 0.15,
            'length_bonus': 0.10
        }
        
        final_score = sum(scores[key] * weights[key] for key in weights)
        
        return final_score, scores

# --- Duplicate Detection ---

def calculate_content_hash(text):
    """Calculate hash of normalized content to detect duplicates"""
    if not text:
        return None
        
    # Normalize text by removing extra whitespace and converting to lowercase
    normalized = ' '.join(text.lower().split())
    return hashlib.md5(normalized.encode()).hexdigest()

def is_duplicate_content(text):
    """Check if content is duplicate based on hash"""
    content_hash = calculate_content_hash(text)
    if not content_hash:
        return True
        
    if content_hash in processed_content_hashes:
        return True
    else:
        processed_content_hashes.add(content_hash)
        return False

# --- Enhanced Helper Functions ---

def extract_text_from_url(url):
    """Enhanced text extraction with comprehensive content parsing"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
        response = requests.get(url, timeout=15, headers=headers)
        response.raise_for_status()
        
        # Initialize content extractor
        extractor = EnhancedContentExtractor()
        content_data = extractor.extract_comprehensive_content(url, response.text)
        
        return content_data
        
    except requests.RequestException as e:
        print(f"Error fetching URL {url}: {e}")
        return None

def preprocess_text(text):
    """Enhanced text preprocessing for TF-IDF"""
    if not text:
        return ""
        
    # Convert to lowercase and remove punctuation
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ''.join([char for char in text if not char.isdigit()])
    
    # Tokenize and remove stopwords
    try:
        tokens = nltk.word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
        return ' '.join(tokens)
    except:
        # Fallback if NLTK fails
        words = text.split()
        return ' '.join([word for word in words if len(word) > 2])

def get_enhanced_keywords(content_data, top_n=15):
    """Extract keywords using multiple methods"""
    content = content_data['main_content']
    
    if not content or len(content.split()) < 50:
        return []
    
    try:
        # Method 1: TF-IDF keywords
        preprocessed_text = preprocess_text(content)
        if preprocessed_text:
            vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform([preprocessed_text])
            feature_names = vectorizer.get_feature_names_out()
            tfidf_scores = tfidf_matrix.toarray().flatten()
            tfidf_dict = dict(zip(feature_names, tfidf_scores))
            tfidf_keywords = sorted(tfidf_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
            tfidf_terms = [term for term, score in tfidf_keywords]
        else:
            tfidf_terms = []
        
        # Method 2: Domain-specific keywords from our list
        content_lower = content.lower()
        found_domain_keywords = []
        for keyword in REQUIRED_KEYWORDS:
            if keyword in content_lower:
                found_domain_keywords.append(keyword)
        
        # Method 3: Extract from headings and title
        title_keywords = []
        title = content_data['metadata'].get('title', '')
        if title:
            title_words = [word.lower() for word in title.split() if len(word) > 3]
            title_keywords.extend(title_words)
            
        heading_keywords = []
        for heading in content_data.get('headings', []):
            heading_words = [word.lower() for word in heading.split() if len(word) > 3]
            heading_keywords.extend(heading_words)
        
        # Combine all keywords, prioritizing domain keywords
        all_keywords = found_domain_keywords[:5] + tfidf_terms[:8] + title_keywords[:2]
        
        # Remove duplicates while preserving order
        final_keywords = []
        seen = set()
        for keyword in all_keywords:
            if keyword not in seen:
                final_keywords.append(keyword)
                seen.add(keyword)
                
        return final_keywords[:top_n]
        
    except Exception as e:
        print(f"Error extracting keywords: {e}")
        return []

def summarize_text(text):
    """Enhanced text summarization with error handling"""
    if not text or len(text.split()) < 50:
        return text[:200] + "..." if len(text) > 200 else text
    
    try:
        # Limit text length for summarization
        max_chunk_length = 2500
        text_to_summarize = text[:max_chunk_length]
        
        summary = summarizer(
            text_to_summarize, 
            max_length=200, 
            min_length=50, 
            do_sample=False
        )[0]['summary_text']
        
        return summary
        
    except Exception as e:
        print(f"Summarization failed: {e}")
        # Fallback: return first few sentences
        sentences = text.split('.')[:3]
        return '. '.join(sentences) + '.'

def insert_enhanced_data(data):
    """Insert enhanced data into MongoDB with error handling"""
    try:
        client = MongoClient("mongodb://localhost:27017/")
        db = client["knowledge_base"]
        collection = db["Summaries"]
        
        # Check if URL already exists
        if collection.find_one({"link": data['url']}):
            print(f"URL already exists in database: {data['url']}")
            return False
        
        # Prepare document
        document = {
            "link": data['url'],
            "title": data.get('title', ''),
            "annotations": ', '.join(data.get('keywords', [])),
            "summary": data.get('summary', ''),
            "quality_score": data.get('quality_score', 0),
            "technical_depth": data.get('technical_depth', 0),
            "content_length": data.get('content_length', 0),
            "processed_date": data.get('processed_date', datetime.now().isoformat()),
            "metadata": data.get('metadata', {})
        }
        
        result = collection.insert_one(document)
        if result.inserted_id:
            print(f"✅ Successfully inserted high-quality content: {data['url']}")
            print(f"   Quality Score: {data.get('quality_score', 0):.1f}")
            print(f"   Content Length: {data.get('content_length', 0)} words")
            return True
        else:
            print(f"❌ Failed to insert: {data['url']}")
            return False
            
    except Exception as e:
        print(f"❌ Database error: {e}")
        return False

# --- Main Enhanced Pipeline Function ---

def process_and_store_url(url):
    """
    Enhanced main processing function with comprehensive quality assessment
    """
    global processed_urls
    
    # Skip if already processed
    if url in processed_urls:
        print(f"⏭️  Skipping already processed URL: {url}")
        return False
        
    processed_urls.add(url)
    print(f"\n🔍 Processing URL: {url}")
    
    # Step 1: Extract comprehensive content
    content_data = extract_text_from_url(url)
    if not content_data:
        print(f"❌ Failed to extract content from: {url}")
        return False
    
    main_content = content_data.get('main_content', '')
    
    # Step 2: Basic content validation
    if not main_content or len(main_content.split()) < MINIMUM_CONTENT_LENGTH:
        print(f"❌ Content too short: {len(main_content.split()) if main_content else 0} words")
        return False
    
    # Step 3: Duplicate detection
    if is_duplicate_content(main_content):
        print(f"❌ Duplicate content detected: {url}")
        return False
    
    # Step 4: Comprehensive quality assessment
    try:
        assessor = ContentQualityAssessor()
        quality_score, score_breakdown = assessor.calculate_comprehensive_quality_score(content_data)
        
        print(f"📊 Quality Assessment:")
        print(f"   Overall Score: {quality_score:.1f}/100")
        print(f"   Technical Depth: {score_breakdown.get('technical_depth', 0):.1f}")
        print(f"   Keyword Diversity: {score_breakdown.get('keyword_diversity', 0):.1f}")
        print(f"   Content Structure: {score_breakdown.get('content_structure', 0):.1f}")
        print(f"   Freshness: {score_breakdown.get('freshness', 0):.1f}")
        
        # Quality gate
        if quality_score < MINIMUM_QUALITY_SCORE:
            print(f"❌ Content rejected - Quality score {quality_score:.1f} below threshold {MINIMUM_QUALITY_SCORE}")
            return False
            
    except Exception as e:
        print(f"❌ Quality assessment failed: {e}")
        return False
    
    # Step 5: Process high-quality content
    try:
        print("✅ High-quality content detected - Processing...")
        
        # Generate summary and keywords
        summary = summarize_text(main_content)
        keywords = get_enhanced_keywords(content_data)
        
        # Prepare enhanced data
        enhanced_data = {
            'url': url,
            'title': content_data['metadata'].get('title', ''),
            'summary': summary,
            'keywords': keywords,
            'quality_score': quality_score,
            'technical_depth': score_breakdown.get('technical_depth', 0),
            'content_length': content_data['content_length'],
            'processed_date': datetime.now().isoformat(),
            'metadata': content_data['metadata']
        }
        
        # Store in database
        success = insert_enhanced_data(enhanced_data)
        if success:
            print(f"🎉 Successfully processed and stored: {url}")
            return True
        else:
            print(f"❌ Failed to store in database: {url}")
            return False
            
    except Exception as e:
        print(f"❌ Error processing content: {e}")
        return False

# --- Alternative function for processing with pre-fetched content ---

def process_and_store_url_with_content(url, html_content):
    """Process URL with pre-fetched HTML content (for async crawler)"""
    global processed_urls
    
    if url in processed_urls:
        return False
        
    processed_urls.add(url)
    print(f"\n🔍 Processing URL: {url}")
    
    try:
        # Extract content from provided HTML
        extractor = EnhancedContentExtractor()
        content_data = extractor.extract_comprehensive_content(url, html_content)
        
        main_content = content_data.get('main_content', '')
        
        # Validation and processing (same as above)
        if not main_content or len(main_content.split()) < MINIMUM_CONTENT_LENGTH:
            print(f"❌ Content too short: {len(main_content.split()) if main_content else 0} words")
            return False
        
        if is_duplicate_content(main_content):
            print(f"❌ Duplicate content detected: {url}")
            return False
        
        # Quality assessment
        assessor = ContentQualityAssessor()
        quality_score, score_breakdown = assessor.calculate_comprehensive_quality_score(content_data)
        
        if quality_score < MINIMUM_QUALITY_SCORE:
            print(f"❌ Quality score {quality_score:.1f} below threshold")
            return False
        
        # Process and store
        summary = summarize_text(main_content)
        keywords = get_enhanced_keywords(content_data)
        
        enhanced_data = {
            'url': url,
            'title': content_data['metadata'].get('title', ''),
            'summary': summary,
            'keywords': keywords,
            'quality_score': quality_score,
            'technical_depth': score_breakdown.get('technical_depth', 0),
            'content_length': content_data['content_length'],
            'processed_date': datetime.now().isoformat(),
            'metadata': content_data['metadata']
        }
        
        return insert_enhanced_data(enhanced_data)
        
    except Exception as e:
        print(f"❌ Error processing: {e}")
        return False
