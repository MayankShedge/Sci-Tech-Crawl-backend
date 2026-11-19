import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, parse_qs, urlencode, urlunparse
import time
import asyncio
import aiohttp
from langdetect import detect, LangDetectException
import re
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import random

# Import the enhanced processing functions
from processing_pipeline import process_and_store_url, process_and_store_url_with_content

# --- ENHANCED CRAWLER OPTIMIZATION LISTS ---

# Comprehensive keyword list for URL filtering
REQUIRED_KEYWORDS = [
    # AI/ML keywords
    'ai', 'artificial-intelligence', 'machine-learning', 'ml', 'data-science', 'deep-learning',
    'neural', 'nlp', 'computer-vision', 'pytorch', 'tensorflow', 'keras', 'transformers',
    
    # Cybersecurity keywords  
    'cybersecurity', 'security', 'encryption', 'malware', 'vulnerability', 'penetration-testing',
    'ethical-hacking', 'zero-day', 'ransomware', 'firewall', 'threat-detection',
    
    # Technology keywords
    'quantum', 'blockchain', 'cryptocurrency', 'cloud-computing', 'docker', 'kubernetes',
    'microservices', 'api', 'database', 'distributed-systems', 'devops', 'containers',
    
    # Research & Academic keywords
    'research', 'study', 'analysis', 'experiment', 'methodology', 'algorithm', 'framework',
    'model', 'system', 'architecture', 'implementation', 'evaluation', 'benchmark',
    'performance', 'optimization', 'scalability',
    
    # Scientific domains
    'robotics', 'biotech', 'biotechnology', 'science', 'tech', 'technology', 'innovation',
    'engineering', 'computing', 'development', 'neuroscience', 'genomics', 'space',
    'software', 'analytics', 'automation', 'digital', 'network', 'internet',
    
    # Quality content indicators
    'tutorial', 'guide', 'documentation', 'best-practices', 'review', 'survey',
    'overview', 'introduction', 'paper', 'journal', 'conference', 'arxiv', 'doi',
    'publication', 'news', 'article', 'blog', 'post'
]

# Domains to completely exclude
EXCLUDED_DOMAINS = [
    'facebook.com', 'twitter.com', 'x.com', 'linkedin.com', 'instagram.com', 
    'youtube.com', 'tiktok.com', 'pinterest.com', 'snapchat.com', 'whatsapp.com',
    'amazon.com', 'ebay.com', 'walmart.com', 'target.com', 'bestbuy.com',
    'advertising.com', 'ads.google.com', 'doubleclick.net'
]

# Path keywords to exclude
EXCLUDED_PATH_KEYWORDS = [
    'login', 'signin', 'signup', 'register', 'account', 'profile', 'dashboard',
    'cart', 'checkout', 'payment', 'billing', 'subscribe', 'newsletter',
    'about', 'about-us', 'contact', 'contact-us', 'privacy', 'terms', 'policy',
    'careers', 'jobs', 'support', 'help', 'faq', 'sitemap', 'search',
    'download', 'pdf', 'user', 'admin', 'wp-admin', 'wp-content',
    'mailto:', 'tel:', 'javascript:', '#'
]

# --- SMART URL FILTERING CLASSES ---

class DomainClassifier:
    def __init__(self):
        # High-priority domains (academic, research, leading tech companies)
        self.high_priority_domains = [
            # Academic and research
            'arxiv.org', 'ieee.org', 'acm.org', 'nature.com', 'science.org',
            'mit.edu', 'stanford.edu', 'berkeley.edu', 'cmu.edu', 'harvard.edu',
            
            # Leading tech companies research blogs
            'research.google.com', 'openai.com', 'deepmind.com', 'ai.googleblog.com',
            'research.microsoft.com', 'research.apple.com', 'ai.facebook.com',
            'bair.berkeley.edu', 'blog.ml.cmu.edu', 'ai.stanford.edu',
            
            # Top-tier tech news and analysis
            'techcrunch.com', 'arstechnica.com', 'wired.com', 'theverge.com',
            'spectrum.ieee.org', 'technologyreview.com'
        ]
        
        # Medium-priority domains (good tech content but more commercial)
        self.medium_priority_domains = [
            'zdnet.com', 'computerworld.com', 'infoworld.com', 'cio.com',
            'csoonline.com', 'securityweek.com', 'darkreading.com',
            'venturebeat.com', 'techrepublic.com', 'engadget.com',
            'mashable.com', 'gizmodo.com', 'digitaltrends.com'
        ]
        
        # Specialized high-quality sources
        self.specialized_domains = {
            'ai_ml': [
                'machinelearningmastery.com', 'kdnuggets.com', 'towardsdatascience.com',
                'analyticsvidhya.com', 'datacamp.com', 'kaggle.com'
            ],
            'cybersecurity': [
                'krebsonsecurity.com', 'schneier.com', 'infosecurity-magazine.com',
                'bleepingcomputer.com', 'thehackernews.com', 'cyberscoop.com'
            ],
            'blockchain': [
                'cointelegraph.com', 'coindesk.com', 'decrypt.co', 'theblock.co',
                'blockonomi.com', 'bitcoinmagazine.com'
            ],
            'quantum': [
                'thequantuminsider.com', 'quantumcomputing.com', 'quantamagazine.org'
            ]
        }

    def get_domain_priority(self, url):
        """Determine domain priority for crawling decisions"""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower().replace('www.', '')
            
            # Check high-priority domains
            if any(hp_domain in domain for hp_domain in self.high_priority_domains):
                return 4  # Highest priority
            
            # Check for academic domains (.edu, .gov)
            if domain.endswith('.edu') or domain.endswith('.gov'):
                return 4
            
            # Check specialized domains
            for category, domains in self.specialized_domains.items():
                if any(spec_domain in domain for spec_domain in domains):
                    return 3  # High priority
            
            # Check medium-priority domains
            if any(mp_domain in domain for mp_domain in self.medium_priority_domains):
                return 2  # Medium priority
            
            return 1  # Standard priority
            
        except Exception:
            return 1

class SmartURLFilter:
    def __init__(self):
        self.domain_classifier = DomainClassifier()
        self.processed_urls = set()
        
        # Enhanced exclusion patterns
        self.excluded_extensions = [
            '.pdf', '.doc', '.docx', '.ppt', '.pptx', '.xls', '.xlsx',
            '.jpg', '.jpeg', '.png', '.gif', '.svg', '.ico', '.webp',
            '.mp3', '.mp4', '.avi', '.mov', '.wmv', '.flv', '.webm',
            '.zip', '.rar', '.tar', '.gz', '.7z',
            '.css', '.js', '.xml', '.json', '.rss', '.atom'
        ]
        
        self.excluded_patterns = [
            r'/api/', r'/admin/', r'/wp-admin/', r'/wp-content/',
            r'/login/', r'/signin/', r'/signup/', r'/register/',
            r'/cart/', r'/checkout/', r'/payment/', r'/billing/',
            r'/privacy/', r'/terms/', r'/cookie/', r'/gdpr/',
            r'/contact/', r'/about/', r'/careers/', r'/jobs/',
            r'/tag/', r'/tags/', r'/category/', r'/categories/',
            r'/author/', r'/user/', r'/profile/', r'/dashboard/',
            r'\?page=', r'\?sort=', r'\?filter=', r'\?search=',
            r'#comment', r'#reply', r'#respond'
        ]

    def normalize_url(self, url):
        """Normalize URL by removing tracking parameters and fragments"""
        try:
            parsed = urlparse(url)
            
            # Remove common tracking and analytics parameters
            tracking_params = [
                'utm_source', 'utm_medium', 'utm_campaign', 'utm_term', 'utm_content',
                'ref', 'source', 'campaign', 'medium', 'gclid', 'fbclid',
                '_ga', '_gac', '_gid', 'mc_cid', 'mc_eid'
            ]
            
            query_params = parse_qs(parsed.query)
            filtered_params = {k: v for k, v in query_params.items() 
                             if k not in tracking_params}
            
            new_query = urlencode(filtered_params, doseq=True)
            
            # Normalize path (remove trailing slash for consistency)
            normalized_path = parsed.path.rstrip('/')
            if not normalized_path:
                normalized_path = '/'
            
            normalized_url = urlunparse((
                parsed.scheme,
                parsed.netloc.lower(),
                normalized_path,
                parsed.params,
                new_query,
                ''  # Remove fragment
            ))
            
            return normalized_url
            
        except Exception:
            return url

    def calculate_url_relevance_score(self, url):
        """Calculate comprehensive URL relevance score"""
        try:
            parsed_url = urlparse(url)
            score = 0
            factors = {}
            
            # 1. Domain Priority Score (0-40 points)
            domain_priority = self.domain_classifier.get_domain_priority(url)
            domain_score = domain_priority * 10
            score += domain_score
            factors['domain_priority'] = domain_priority
            
            # 2. URL Structure Analysis (0-30 points)
            url_text = f"{parsed_url.path} {parsed_url.query}".lower()
            
            # Academic/research patterns
            academic_patterns = [
                r'\b(paper|research|study|analysis|report)\b',
                r'\b(journal|conference|proceedings|publication)\b',
                r'/\d{4}/',  # Year in path
                r'arxiv|doi|pmid'
            ]
            
            academic_score = 0
            for pattern in academic_patterns:
                if re.search(pattern, url_text):
                    academic_score += 5
            
            score += min(academic_score, 15)
            factors['academic_indicators'] = min(academic_score, 15)
            
            # Technical content patterns
            tech_patterns = [
                r'\b(algorithm|framework|model|system|api)\b',
                r'\b(tutorial|guide|documentation|howto)\b',
                r'\b(review|comparison|analysis|benchmark)\b'
            ]
            
            tech_score = 0
            for pattern in tech_patterns:
                if re.search(pattern, url_text):
                    tech_score += 3
                    
            score += min(tech_score, 15)
            factors['tech_indicators'] = min(tech_score, 15)
            
            # 3. Keyword Matching (0-20 points)
            keyword_matches = 0
            for keyword in REQUIRED_KEYWORDS:
                if keyword in url.lower():
                    keyword_matches += 1
            
            keyword_score = min(keyword_matches * 2, 20)
            score += keyword_score
            factors['keyword_matches'] = keyword_matches
            
            # 4. URL Quality Indicators (0-10 points)
            quality_score = 0
            
            # Prefer readable URLs over random strings
            if re.search(r'/[a-zA-Z\-]{3,}/', parsed_url.path):
                quality_score += 3
            
            # Date structure indicates organized content
            if re.search(r'/\d{4}/\d{1,2}/', parsed_url.path):
                quality_score += 4
            
            # Clean path without too many parameters
            if len(parse_qs(parsed_url.query)) <= 2:
                quality_score += 3
                
            score += quality_score
            factors['url_quality'] = quality_score
            
            return min(score, 100), factors
            
        except Exception as e:
            return 0, {'error': str(e)}

    def is_relevant_link(self, url, min_score=25):
        """Enhanced relevance checking with comprehensive scoring"""
        try:
            # Basic validation
            parsed_url = urlparse(url)
            
            # Check scheme
            if parsed_url.scheme not in ['http', 'https']:
                return False, "Invalid scheme"
            
            # Check file extensions
            if any(parsed_url.path.lower().endswith(ext) for ext in self.excluded_extensions):
                return False, "Excluded file type"
            
            # Check excluded domains
            domain = parsed_url.netloc.lower()
            if any(excluded in domain for excluded in EXCLUDED_DOMAINS):
                return False, "Excluded domain"
            
            # Check excluded patterns
            url_lower = url.lower()
            for pattern in self.excluded_patterns:
                if re.search(pattern, url_lower):
                    return False, f"Excluded pattern: {pattern}"
            
            # Normalize and check for duplicates
            normalized_url = self.normalize_url(url)
            if normalized_url in self.processed_urls:
                return False, "Already processed"
            
            # Calculate relevance score
            relevance_score, factors = self.calculate_url_relevance_score(url)
            
            # Adjust threshold based on domain priority
            domain_priority = factors.get('domain_priority', 1)
            if domain_priority >= 4:
                effective_threshold = min_score * 0.6  # Lower threshold for high-priority domains
            elif domain_priority >= 3:
                effective_threshold = min_score * 0.8
            else:
                effective_threshold = min_score
            
            if relevance_score >= effective_threshold:
                self.processed_urls.add(normalized_url)
                return True, f"Score: {relevance_score:.1f}, Factors: {factors}"
            else:
                return False, f"Low score: {relevance_score:.1f} < {effective_threshold:.1f}"
                
        except Exception as e:
            return False, f"Error: {e}"

# --- ENHANCED CRAWLER CLASSES ---

class AsyncCrawler:
    """Asynchronous web crawler for improved performance"""
    
    def __init__(self, max_concurrent=3, delay_range=(1, 3)):
        self.max_concurrent = max_concurrent
        self.delay_range = delay_range
        self.session = None
        
    async def fetch_url(self, url):
        """Fetch URL content asynchronously with error handling"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            }
            
            async with self.session.get(
                url, 
                timeout=aiohttp.ClientTimeout(total=15),
                headers=headers
            ) as response:
                
                if response.status == 200:
                    content_type = response.headers.get('content-type', '').lower()
                    if 'text/html' in content_type:
                        content = await response.text()
                        
                        # Basic language detection
                        try:
                            if len(content) > 100 and detect(content[:1000]) == 'en':
                                return url, content
                            else:
                                return url, None
                        except LangDetectException:
                            return url, content  # Proceed if detection fails
                    else:
                        return url, None
                else:
                    return url, None
                    
        except Exception as e:
            print(f"Error fetching {url}: {e}")
            return url, None

    async def fetch_urls_batch(self, urls):
        """Fetch multiple URLs concurrently"""
        connector = aiohttp.TCPConnector(
            limit=self.max_concurrent,
            limit_per_host=2,  # Be respectful to individual hosts
            ttl_dns_cache=300,
            use_dns_cache=True
        )
        
        async with aiohttp.ClientSession(connector=connector) as session:
            self.session = session
            
            # Add random delays between requests
            tasks = []
            for i, url in enumerate(urls):
                delay = random.uniform(*self.delay_range) * i / len(urls)
                task = asyncio.create_task(self.delayed_fetch(url, delay))
                tasks.append(task)
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            return [(url, content) for url, content in results if content is not None]

    async def delayed_fetch(self, url, delay):
        """Fetch URL with random delay to be respectful"""
        await asyncio.sleep(delay)
        return await self.fetch_url(url)

class EnhancedCrawler:
    """Main enhanced crawler with smart filtering and async capabilities"""
    
    def __init__(self, max_concurrent=3, use_async=True):
        self.url_filter = SmartURLFilter()
        self.async_crawler = AsyncCrawler(max_concurrent) if use_async else None
        self.use_async = use_async
        self.stats = {
            'pages_processed': 0,
            'pages_stored': 0,
            'pages_rejected': 0,
            'links_found': 0,
            'links_filtered': 0
        }

    def extract_links_from_content(self, base_url, html_content):
        """Extract and filter links from HTML content"""
        try:
            soup = BeautifulSoup(html_content, "html.parser")
            links = set()
            
            for link_tag in soup.find_all("a", href=True):
                href = link_tag.get("href")
                if href:
                    full_url = urljoin(base_url, href)
                    links.add(full_url)
            
            self.stats['links_found'] += len(links)
            
            # Filter relevant links
            relevant_links = []
            for link in links:
                is_relevant, reason = self.url_filter.is_relevant_link(link)
                if is_relevant:
                    relevant_links.append(link)
                    print(f"✅ Relevant link found: {link} ({reason})")
                else:
                    self.stats['links_filtered'] += 1
                    if 'Low score' in reason:
                        print(f"⚠️  Filtered: {link} ({reason})")
            
            return relevant_links
            
        except Exception as e:
            print(f"Error extracting links from {base_url}: {e}")
            return []

    def process_urls_sync(self, urls):
        """Process URLs synchronously"""
        results = []
        
        for url in urls:
            try:
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                }
                response = requests.get(url, timeout=15, headers=headers)
                response.raise_for_status()
                
                # Language detection
                try:
                    if detect(response.text[:1000]) == 'en':
                        results.append((url, response.text))
                    else:
                        print(f"⚠️  Skipping non-English content: {url}")
                except LangDetectException:
                    results.append((url, response.text))  # Proceed if detection fails
                
                # Be respectful with delays
                time.sleep(random.uniform(1, 2))
                
            except Exception as e:
                print(f"Error fetching {url}: {e}")
                
        return results

    async def process_urls_async(self, urls):
        """Process URLs asynchronously"""
        if not self.async_crawler:
            return []
            
        try:
            results = await self.async_crawler.fetch_urls_batch(urls)
            return results
        except Exception as e:
            print(f"Async processing error: {e}")
            return []

    def crawl(self, seed_urls, max_pages=100, batch_size=5):
        """Main crawling method with enhanced features"""
        
        print(f"🚀 Starting Enhanced Crawler")
        print(f"   Max pages: {max_pages}")
        print(f"   Batch size: {batch_size}")
        print(f"   Async mode: {self.use_async}")
        print(f"   Seed URLs: {len(seed_urls)}")
        
        # Initialize crawling queue
        crawl_queue = deque(seed_urls)
        visited_urls = set()
        
        while crawl_queue and self.stats['pages_processed'] < max_pages:
            
            # Prepare batch for processing
            current_batch = []
            while crawl_queue and len(current_batch) < batch_size:
                url = crawl_queue.popleft()
                if url not in visited_urls:
                    current_batch.append(url)
                    visited_urls.add(url)
            
            if not current_batch:
                break
            
            print(f"\n📦 Processing batch of {len(current_batch)} URLs...")
            
            # Fetch content (async or sync)
            if self.use_async:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    batch_results = loop.run_until_complete(self.process_urls_async(current_batch))
                finally:
                    loop.close()
            else:
                batch_results = self.process_urls_sync(current_batch)
            
            # Process each URL in the batch
            for url, html_content in batch_results:
                
                if self.stats['pages_processed'] >= max_pages:
                    break
                    
                print(f"\n[{self.stats['pages_processed'] + 1}/{max_pages}] 🔍 Processing: {url}")
                
                # Process and store content
                try:
                    success = process_and_store_url_with_content(url, html_content)
                    
                    if success:
                        self.stats['pages_stored'] += 1
                        print(f"✅ Successfully stored high-quality content")
                    else:
                        self.stats['pages_rejected'] += 1
                        print(f"❌ Content rejected (quality/duplicate)")
                        
                except Exception as e:
                    print(f"❌ Processing error: {e}")
                    self.stats['pages_rejected'] += 1
                
                self.stats['pages_processed'] += 1
                
                # Extract new links for future crawling
                try:
                    new_links = self.extract_links_from_content(url, html_content)
                    
                    # Add new links to queue (prioritize by relevance)
                    for new_link in new_links:
                        if new_link not in visited_urls and len(crawl_queue) < max_pages:
                            crawl_queue.append(new_link)
                    
                    print(f"🔗 Found {len(new_links)} relevant links. Queue size: {len(crawl_queue)}")
                    
                except Exception as e:
                    print(f"Error extracting links: {e}")
            
            # Show progress
            self.show_progress()
            
            # Brief pause between batches
            if not self.use_async:
                time.sleep(2)
        
        # Final statistics
        self.show_final_stats()

    def show_progress(self):
        """Display crawling progress"""
        total = self.stats['pages_processed']
        stored = self.stats['pages_stored']
        rejected = self.stats['pages_rejected']
        
        if total > 0:
            success_rate = (stored / total) * 100
            print(f"📊 Progress: {total} processed | {stored} stored ({success_rate:.1f}%) | {rejected} rejected")

    def show_final_stats(self):
        """Display final crawling statistics"""
        print(f"\n🎯 CRAWLING COMPLETED")
        print(f"{'='*50}")
        print(f"Pages Processed: {self.stats['pages_processed']}")
        print(f"Pages Stored: {self.stats['pages_stored']}")
        print(f"Pages Rejected: {self.stats['pages_rejected']}")
        print(f"Links Found: {self.stats['links_found']}")
        print(f"Links Filtered: {self.stats['links_filtered']}")
        
        if self.stats['pages_processed'] > 0:
            success_rate = (self.stats['pages_stored'] / self.stats['pages_processed']) * 100
            print(f"Success Rate: {success_rate:.1f}%")
        
        if self.stats['links_found'] > 0:
            filter_rate = (self.stats['links_filtered'] / self.stats['links_found']) * 100
            print(f"Link Filter Rate: {filter_rate:.1f}%")

# --- MAIN EXECUTION ---

def start_enhanced_crawler(seed_urls, max_pages=100, use_async=True, batch_size=5):
    """Start the enhanced crawler with all improvements"""
    
    try:
        crawler = EnhancedCrawler(max_concurrent=3, use_async=use_async)
        crawler.crawl(
            seed_urls=seed_urls,
            max_pages=max_pages,
            batch_size=batch_size
        )
        
    except KeyboardInterrupt:
        print(f"\n⏹️  Crawler stopped by user")
    except Exception as e:
        print(f"\n❌ Crawler error: {e}")

if __name__ == "__main__":
    # Enhanced seed URLs list
    enhanced_seed_urls = [
        "https://research.facebook.com/blog/",  # Meta AI Research
        "https://www.microsoft.com/en-us/research/blog/",  # Microsoft Research
        "https://research.uber.com/",  # Uber AI Labs
        "https://research.netflix.com/",  # Netflix Research
        "https://engineering.fb.com/",  # Meta Engineering
        "https://netflixtechblog.com/",  # Netflix Tech Blog
        "https://eng.uber.com/",  # Uber Engineering
        "https://eng.lyft.com/",  # Lyft Engineering
        
        # Specialized AI/ML Publications
        "https://distill.pub/",  # High-quality ML explanations
        "https://huggingface.co/blog",  # HuggingFace ML Blog
        "https://paperswithcode.com/latest",  # Latest ML Papers with Code
        "https://syncedreview.com/",  # AI Industry News
        "https://www.unite.ai/",  # AI News and Analysis
        
        # Advanced Cybersecurity Sources
        "https://threatpost.com/",  # Kaspersky ThreatPost
        "https://cybersecurityventures.com/",  # Cybersecurity Ventures
        "https://blog.checkpoint.com/",  # Check Point Security
        "https://www.crowdstrike.com/blog/",  # CrowdStrike Blog
        
        # DeFi & Advanced Blockchain
        "https://blog.ethereum.org/",  # Ethereum Foundation
        "https://research.paradigm.xyz/",  # Paradigm Research
        "https://messari.io/research",  # Messari Crypto Research
        "https://blog.chain.link/",  # Chainlink Blog
        "https://blog.uniswap.org/",  # Uniswap Protocol
        
        # Advanced Quantum Computing
        "https://www.rigetti.com/blog",  # Rigetti Computing
        "https://ionq.com/posts",  # IonQ Quantum
        "https://blog.xanadu.ai/",  # Xanadu Quantum
        "https://thequantumdaily.com/",  # The Quantum Daily
        
        # Cloud & Infrastructure
        "https://blog.cloudflare.com/",  # Cloudflare Blog
        "https://aws.amazon.com/blogs/aws/",  # AWS Official Blog
        "https://cloud.google.com/blog/",  # Google Cloud Blog
        "https://medium.engineering/",  # Medium Engineering
        
        # Academic Computer Science
        "https://blog.sigplan.org/",  # ACM SIGPLAN Blog
        "https://cacm.acm.org/blogs",  # Communications of ACM Blogs
        "https://jmlr.org/",  # Journal of Machine Learning Research
        
        # Top-tier Conferences (for recent papers)
        "https://neurips.cc/",  # NeurIPS Conference
        "https://icml.cc/",  # ICML Conference
        "https://iclr.cc/",  # ICLR Conference
        # AI & Machine Learning (High Priority)
        "https://openai.com/blog/",
        "https://ai.googleblog.com/",
        "https://bair.berkeley.edu/blog/",
        "https://blog.ml.cmu.edu/",
        "https://ai.stanford.edu/blog/",
        "https://machinelearningmastery.com/",
        "https://aws.amazon.com/blogs/machine-learning/",
        "https://blogs.nvidia.com/blog/category/ai/",
        "https://blog.deepmind.com/",
        "https://research.apple.com/blog",
        "https://blogs.microsoft.com/ai/",
        
        # News & Analysis
        "https://news.mit.edu/topic/artificial-intelligence",
        "https://www.artificialintelligence-news.com/",
        "https://aimagazine.com/",
        "https://thegradient.pub/",
        "https://www.aitrends.com/",
        "https://kdnuggets.com/",
        "https://www.marktechpost.com/",
        
        # Cybersecurity
        "https://www.infosecurity-magazine.com/",
        "https://www.csoonline.com/",
        "https://securityweek.com/",
        "https://blog.akamai.com/security",
        "https://blogs.sophos.com/",
        "https://www.welivesecurity.com/",
        "https://www.bleepingcomputer.com/",
        "https://cyberscoop.com/",
        "https://therecord.media/",
        "https://www.sans.org/blog/",
        
        # Blockchain & Crypto
        "https://cointelegraph.com/",
        "https://www.coindesk.com/",
        "https://decrypt.co/",
        "https://theblock.co/",
        "https://crypto.news/",
        "https://bitcoinmagazine.com/",
        "https://blockworks.co/",
        
        # Quantum Computing
        "https://thequantuminsider.com/",
        "https://www.quantinuum.com/news/blog",
        "https://qiskit.org/blog/",
        "https://www.ibm.com/quantum/blog",
        "https://research.google/blog/quantum-ai/",
        
        # Technology & Development
        "https://stackoverflow.blog/",
        "https://www.digitalocean.com/community/tutorials",
        "https://www.freecodecamp.org/news/",
        "https://arstechnica.com/",
        "https://techcrunch.com/",
        "https://www.wired.com/",
        
        # Academic Sources
        "https://arxiv.org/list/cs.AI/recent",
        "https://arxiv.org/list/cs.CR/recent",
        "https://arxiv.org/list/cs.LG/recent",
        "https://technews.acm.org/",
        "https://spectrum.ieee.org/",
        "https://www.nature.com/subjects/computer-science",
        "https://cacm.acm.org/"
    ]

    print("🌟 Enhanced Web Crawler Starting...")
    print(f"🔢 Seed URLs: {len(enhanced_seed_urls)}")
    
    # Start the enhanced crawler
    start_enhanced_crawler(
        seed_urls=enhanced_seed_urls,
        max_pages=100,           # Adjust as needed
        use_async=True,          # Use async processing for better performance  
        batch_size=5             # Process 5 URLs concurrently
    )