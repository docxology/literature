"""Configuration management for the literature search module."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


# Browser-like User-Agent strings for PDF downloads
BROWSER_USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15",
]


@dataclass
class LiteratureConfig:
    """Configuration for literature search.
    
    Attributes:
        default_limit: Default number of results per source per search (default: 25).
        max_results: Maximum results to return from any source (default: 100).
        user_agent: User agent string for API requests.
        arxiv_delay: Seconds between arXiv API requests (default: 3.0).
        semanticscholar_delay: Seconds between Semantic Scholar requests (default: 1.5).
        semanticscholar_api_key: Optional API key for Semantic Scholar.
        retry_attempts: Number of retry attempts for failed requests (default: 3).
        retry_delay: Base delay for exponential backoff in seconds (default: 5.0).
        download_dir: Directory for downloaded PDFs (default: data/pdfs).
        timeout: Request timeout in seconds (default: 30.0).
        pdf_download_timeout: Timeout for PDF downloads in seconds (default: 60.0).
        bibtex_file: Path to BibTeX file (default: data/references.bib).
        library_index_file: Path to JSON library index (default: data/library.json).
        summary_dir: Directory for generated summaries (default: data/summaries).
        extracted_text_dir: Directory for extracted PDF text (default: data/extracted_text).
        progress_file: Path to summarization progress file (default: data/summarization_progress.json).
        sources: List of enabled sources (default: arxiv, semanticscholar).
        use_unpaywall: Enable Unpaywall API for open access PDF fallback (default: False).
        unpaywall_email: Email for Unpaywall API (required if use_unpaywall is True).
        download_retry_attempts: Retry attempts for PDF downloads (default: 2).
        download_retry_delay: Base delay for download retry in seconds (default: 2.0).
        use_browser_user_agent: Use browser-like User-Agent for downloads (default: True).
        max_parallel_downloads: Maximum parallel download workers (default: 4).
        max_url_attempts_per_pdf: Maximum total URL attempts per PDF (default: 8).
        max_fallback_strategies: Maximum fallback strategy attempts (default: 3).
        html_text_min_length: Minimum character length for extracted HTML text to be considered valid (default: 2000).
    
    Environment Variables:
        LITERATURE_DEFAULT_LIMIT: Override default_limit.
        LITERATURE_MAX_RESULTS: Override max_results.
        LITERATURE_USER_AGENT: Override user_agent.
        LITERATURE_ARXIV_DELAY: Override arxiv_delay.
        LITERATURE_SEMANTICSCHOLAR_DELAY: Override semanticscholar_delay.
        SEMANTICSCHOLAR_API_KEY: API key for Semantic Scholar.
        LITERATURE_RETRY_ATTEMPTS: Override retry_attempts.
        LITERATURE_RETRY_DELAY: Override retry_delay.
        LITERATURE_DOWNLOAD_DIR: Override download_dir.
        LITERATURE_TIMEOUT: Override timeout.
        LITERATURE_PDF_DOWNLOAD_TIMEOUT: Override pdf_download_timeout.
        LITERATURE_MAX_PDF_DOWNLOAD_SIZE_MB: Override max_pdf_download_size_mb.
        LITERATURE_BIBTEX_FILE: Override bibtex_file.
        LITERATURE_LIBRARY_INDEX: Override library_index_file.
        LITERATURE_SUMMARY_DIR: Override summary_dir.
        LITERATURE_EXTRACTED_TEXT_DIR: Override extracted_text_dir.
        LITERATURE_PROGRESS_FILE: Override progress_file.
        LITERATURE_SOURCES: Comma-separated list of sources (available: arxiv, semanticscholar, biorxiv, pubmed, europepmc, crossref, openalex, dblp).
        LITERATURE_USE_UNPAYWALL: Enable Unpaywall (true/false).
        UNPAYWALL_EMAIL: Email for Unpaywall API.
        LITERATURE_DOWNLOAD_RETRY_ATTEMPTS: Override download_retry_attempts.
        LITERATURE_DOWNLOAD_RETRY_DELAY: Override download_retry_delay.
        LITERATURE_USE_BROWSER_USER_AGENT: Use browser User-Agent (true/false).
        LITERATURE_MAX_PARALLEL_DOWNLOADS: Override max_parallel_downloads.
        LITERATURE_MAX_URL_ATTEMPTS_PER_PDF: Override max_url_attempts_per_pdf.
        LITERATURE_MAX_FALLBACK_STRATEGIES: Override max_fallback_strategies.
        LITERATURE_HTML_TEXT_MIN_LENGTH: Override html_text_min_length.
        LITERATURE_EMBEDDING_MODEL: Override embedding_model.
        LITERATURE_EMBEDDING_DIMENSION: Override embedding_dimension.
        LITERATURE_EMBEDDING_CACHE_DIR: Override embedding_cache_dir.
        LITERATURE_EMBEDDING_CHUNK_SIZE: Override embedding_chunk_size.
        LITERATURE_EMBEDDING_BATCH_SIZE: Override embedding_batch_size.
        LITERATURE_EMBEDDING_FORCE_RESTART_ON_TIMEOUT: Whether to force kill hung Ollama processes (default: true).
        LITERATURE_EMBEDDING_TEST_ENDPOINT_ON_RESTART: Whether to test embedding endpoint when restarting (default: true).
        LITERATURE_EMBEDDING_MAX_TEXT_LENGTH: Maximum character length for documents to embed; documents exceeding this are skipped (default: 250000).
    """
    
    # Search settings
    default_limit: int = 25  # Increased for better coverage
    max_results: int = 100
    user_agent: str = "Research-Template-Bot/1.0 (mailto:admin@example.com)"
    
    # API specific settings
    arxiv_delay: float = 3.0  # Seconds between arXiv requests
    semanticscholar_delay: float = 1.5  # Seconds between Semantic Scholar requests
    semanticscholar_api_key: Optional[str] = None
    retry_attempts: int = 3  # Retry failed requests
    retry_delay: float = 5.0  # Base delay for exponential backoff
    
    # Per-source configuration (can be extended for other sources)
    source_configs: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "arxiv": {
            "delay": 3.0,
            "max_retries": 3,
            "timeout": 30.0,
            "health_check_enabled": True
        },
        "semanticscholar": {
            "delay": 1.5,
            "max_retries": 3,
            "timeout": 30.0,
            "health_check_enabled": True,
            "rate_limit_strategy": "exponential_backoff"
        },
        "pubmed": {
            "delay": 0.34,  # ~3 requests/second (NCBI requirement)
            "max_retries": 3,
            "timeout": 30.0,
            "health_check_enabled": True
        },
        "europepmc": {
            "delay": 0.5,
            "max_retries": 3,
            "timeout": 30.0,
            "health_check_enabled": True
        },
        "crossref": {
            "delay": 1.0,
            "max_retries": 3,
            "timeout": 30.0,
            "health_check_enabled": True
        },
        "openalex": {
            "delay": 0.5,
            "max_retries": 3,
            "timeout": 30.0,
            "health_check_enabled": True
        },
        "dblp": {
            "delay": 1.0,
            "max_retries": 3,
            "timeout": 30.0,
            "health_check_enabled": True
        },
        "biorxiv": {
            "delay": 1.0,
            "max_retries": 3,
            "timeout": 30.0,
            "health_check_enabled": True
        }
    })
    
    # PDF settings
    download_dir: str = "data/pdfs"
    timeout: float = 30.0  # General request timeout (matching source_configs)
    pdf_download_timeout: float = 60.0  # Timeout for PDF downloads (larger files need more time)
    max_pdf_download_size_mb: float = 200.0  # Abort downloads larger than this
    
    # Reference settings
    bibtex_file: str = "data/references.bib"
    library_index_file: str = "data/library.json"
    summary_dir: str = "data/summaries"
    extracted_text_dir: str = "data/extracted_text"
    progress_file: str = "data/summarization_progress.json"
    
    # Enabled sources
    # Available sources: arxiv, semanticscholar, biorxiv, pubmed, europepmc, crossref, openalex, dblp, unpaywall
    # Note: unpaywall requires use_unpaywall=True and unpaywall_email
    # Note: biorxiv is available but may have limited search capabilities
    sources: List[str] = field(default_factory=lambda: [
        "arxiv", 
        "semanticscholar", 
        "biorxiv",
        "pubmed",
        "europepmc",
        "crossref",
        "openalex",
        "dblp"
    ])
    
    # Unpaywall integration (optional - for open access fallback)
    use_unpaywall: bool = True  # Enable by default
    unpaywall_email: str = "research@4dresearch.com"  # Default email for Unpaywall API access
    
    # PDF download retry settings
    download_retry_attempts: int = 2
    download_retry_delay: float = 2.0
    
    # Use browser-like User-Agent for PDF downloads (helps avoid 403 errors)
    use_browser_user_agent: bool = True
    
    # Parallel download settings
    max_parallel_downloads: int = 4  # Maximum parallel download workers
    
    # PDF download attempt limits (to prevent excessive retries)
    max_url_attempts_per_pdf: int = 8  # Maximum total URL attempts per PDF
    max_fallback_strategies: int = 3  # Maximum fallback strategy attempts
    
    # HTML text extraction validation
    html_text_min_length: int = 2000  # Minimum characters for extracted HTML text to be considered a valid paper
    
    # Embedding settings
    embedding_model: str = "embeddinggemma"  # Ollama embedding model name
    embedding_dimension: int = 768  # Expected embedding dimension (embeddinggemma default)
    embedding_cache_dir: str = "data/embeddings"  # Directory for caching embeddings
    embedding_chunk_size: int = 1000  # Maximum tokens per chunk for text splitting (reduced to ensure chunking)
    embedding_batch_size: int = 10  # Number of texts to process in each batch
    embedding_timeout: float = 120.0  # Timeout for embedding requests (increased from 60.0 for large documents)
    embedding_retry_attempts: int = 3  # Number of retry attempts for failed embedding requests
    embedding_retry_delay: float = 2.0  # Initial delay between retries (exponential backoff)
    embedding_restart_ollama_on_timeout: bool = True  # Whether to attempt Ollama restart on timeout
    embedding_force_restart_on_timeout: bool = True  # Whether to force kill hung Ollama processes on timeout
    embedding_test_endpoint_on_restart: bool = True  # Whether to test embedding endpoint when restarting
    embedding_max_text_length: int = 1000000  # Maximum character length for documents to embed (documents exceeding this are skipped) (detects hung state). EmbeddingClient handles chunking automatically.
    embedding_timeout_multiplier_for_long_docs: float = 2.0  # Timeout multiplier for documents >100K chars (default: 2.0)
    embedding_chunk_size_reduction_threshold: int = 100000  # Document length threshold (chars) to reduce chunk size by half (default: 100000)

    @classmethod
    def from_env(cls) -> LiteratureConfig:
        """Create configuration from environment variables.
        
        Reads configuration values from environment variables, falling back
        to defaults if not set.
        
        Returns:
            LiteratureConfig with values from environment or defaults.
        """
        # Parse sources from comma-separated string
        sources_str = os.environ.get("LITERATURE_SOURCES")
        sources = (
            [s.strip() for s in sources_str.split(",") if s.strip()]
            if sources_str
            else None
        )
        
        # Parse boolean environment variables
        use_unpaywall_str = os.environ.get("LITERATURE_USE_UNPAYWALL", "true").lower()
        use_unpaywall = use_unpaywall_str in ("true", "1", "yes")

        use_browser_ua_str = os.environ.get("LITERATURE_USE_BROWSER_USER_AGENT", "true").lower()
        use_browser_user_agent = use_browser_ua_str in ("true", "1", "yes")
        
        return cls(
            default_limit=int(os.environ.get("LITERATURE_DEFAULT_LIMIT", "25")),
            max_results=int(os.environ.get("LITERATURE_MAX_RESULTS", "100")),
            user_agent=os.environ.get(
                "LITERATURE_USER_AGENT",
                "Research-Template-Bot/1.0 (mailto:admin@example.com)"
            ),
            arxiv_delay=float(os.environ.get("LITERATURE_ARXIV_DELAY", "3.0")),
            semanticscholar_delay=float(os.environ.get("LITERATURE_SEMANTICSCHOLAR_DELAY", "1.5")),
            semanticscholar_api_key=os.environ.get("SEMANTICSCHOLAR_API_KEY"),
            retry_attempts=int(os.environ.get("LITERATURE_RETRY_ATTEMPTS", "3")),
            retry_delay=float(os.environ.get("LITERATURE_RETRY_DELAY", "5.0")),
            download_dir=os.environ.get("LITERATURE_DOWNLOAD_DIR", "data/pdfs"),
            timeout=float(os.environ.get("LITERATURE_TIMEOUT", "30.0")),
            pdf_download_timeout=float(os.environ.get("LITERATURE_PDF_DOWNLOAD_TIMEOUT", "60.0")),
            max_pdf_download_size_mb=float(os.environ.get("LITERATURE_MAX_PDF_DOWNLOAD_SIZE_MB", "200.0")),
            bibtex_file=os.environ.get("LITERATURE_BIBTEX_FILE", "data/references.bib"),
            library_index_file=os.environ.get("LITERATURE_LIBRARY_INDEX", "data/library.json"),
            summary_dir=os.environ.get("LITERATURE_SUMMARY_DIR", "data/summaries"),
            extracted_text_dir=os.environ.get("LITERATURE_EXTRACTED_TEXT_DIR", "data/extracted_text"),
            progress_file=os.environ.get("LITERATURE_PROGRESS_FILE", "data/summarization_progress.json"),
            sources=sources if sources else [
                "arxiv", 
                "semanticscholar", 
                "biorxiv",
                "pubmed",
                "europepmc",
                "crossref",
                "openalex",
                "dblp"
            ],
            use_unpaywall=use_unpaywall,
            unpaywall_email=os.environ.get("UNPAYWALL_EMAIL", "research@4dresearch.com"),
            download_retry_attempts=int(os.environ.get("LITERATURE_DOWNLOAD_RETRY_ATTEMPTS", "2")),
            download_retry_delay=float(os.environ.get("LITERATURE_DOWNLOAD_RETRY_DELAY", "2.0")),
            use_browser_user_agent=use_browser_user_agent,
            max_parallel_downloads=int(os.environ.get("LITERATURE_MAX_PARALLEL_DOWNLOADS", "4")),
            max_url_attempts_per_pdf=int(os.environ.get("LITERATURE_MAX_URL_ATTEMPTS_PER_PDF", "8")),
            max_fallback_strategies=int(os.environ.get("LITERATURE_MAX_FALLBACK_STRATEGIES", "3")),
            html_text_min_length=int(os.environ.get("LITERATURE_HTML_TEXT_MIN_LENGTH", "2000")),
            embedding_model=os.environ.get("LITERATURE_EMBEDDING_MODEL", "embeddinggemma"),
            embedding_dimension=int(os.environ.get("LITERATURE_EMBEDDING_DIMENSION", "768")),
            embedding_cache_dir=os.environ.get("LITERATURE_EMBEDDING_CACHE_DIR", "data/embeddings"),
            embedding_chunk_size=int(os.environ.get("LITERATURE_EMBEDDING_CHUNK_SIZE", "2000")),
            embedding_batch_size=int(os.environ.get("LITERATURE_EMBEDDING_BATCH_SIZE", "10")),
            embedding_timeout=float(os.environ.get("LITERATURE_EMBEDDING_TIMEOUT", "120.0")),
            embedding_retry_attempts=int(os.environ.get("LITERATURE_EMBEDDING_RETRY_ATTEMPTS", "3")),
            embedding_retry_delay=float(os.environ.get("LITERATURE_EMBEDDING_RETRY_DELAY", "2.0")),
            embedding_restart_ollama_on_timeout=os.environ.get("LITERATURE_EMBEDDING_RESTART_OLLAMA_ON_TIMEOUT", "true").lower() in ("true", "1", "yes"),
            embedding_force_restart_on_timeout=os.environ.get("LITERATURE_EMBEDDING_FORCE_RESTART_ON_TIMEOUT", "true").lower() in ("true", "1", "yes"),
            embedding_test_endpoint_on_restart=os.environ.get("LITERATURE_EMBEDDING_TEST_ENDPOINT_ON_RESTART", "true").lower() in ("true", "1", "yes"),
            embedding_max_text_length=int(os.environ.get("LITERATURE_EMBEDDING_MAX_TEXT_LENGTH", "1000000")),
            embedding_timeout_multiplier_for_long_docs=float(os.environ.get("LITERATURE_EMBEDDING_TIMEOUT_MULTIPLIER_FOR_LONG_DOCS", "2.0")),
            embedding_chunk_size_reduction_threshold=int(os.environ.get("LITERATURE_EMBEDDING_CHUNK_SIZE_REDUCTION_THRESHOLD", "100000")),
        )

