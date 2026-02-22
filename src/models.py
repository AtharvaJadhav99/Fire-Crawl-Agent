from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class CompanyAnalysis(BaseModel):
    """Structured output for LLM company analysis focused on developer tools"""
    pricing_model: str  # Free, Freemium, Paid, Enterprise, Unknown
    is_open_source: Optional[bool] = None
    tech_stack: Optional[List[str]] = None
    description: str = ""
    api_available: Optional[bool] = None
    language_support: Optional[List[str]] = None
    integration_capabilities: Optional[List[str]] = None


class CompanyInfo(BaseModel):
    name: str
    description: str
    website: str
    pricing_model: Optional[str] = None
    is_open_source: Optional[bool] = None
    tech_stack: List[str] = Field(default_factory=list)
    competitors: List[str] = Field(default_factory=list)
    # Developer-specific fields
    api_available: Optional[bool] = None
    language_support: List[str] = Field(default_factory=list)
    integration_capabilities: List[str] = Field(default_factory=list)
    developer_experience_rating: Optional[str] = None  # Poor, Good, Excellent


class ResearchState(BaseModel):
    query: str
    extracted_tools: List[str] = Field(default_factory=list)  # Tools extracted from articles
    companies: List[CompanyInfo] = Field(default_factory=list)
    search_results: List[Dict[str, Any]] = Field(default_factory=list)
    analysis: Optional[str] = None
