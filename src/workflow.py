from langchain_groq import ChatGroq
from typing import Dict, Any
import difflib
import re
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from .models import ResearchState, CompanyInfo, CompanyAnalysis
from .firecrawl import FirecrawlService
from .prompts import DeveloperToolsPrompts

class Workflow:
    def __init__(self):
        self.firecrawl = FirecrawlService()
        self.llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
        self.prompts = DeveloperToolsPrompts()
        self.workflow = self._build_workflow()

    def _build_workflow(self):
        graph = StateGraph(ResearchState)
        graph.add_node("extract_tools", self._extract_tools_step)
        graph.add_node("research", self._research_step)
        graph.add_node("analyze", self._analyze_step)
        graph.set_entry_point("extract_tools")
        graph.add_edge("extract_tools", "research")
        graph.add_edge("research", "analyze")
        graph.add_edge("analyze", END)
        return graph.compile()

    def _extract_tools_step(self, state: ResearchState) -> Dict[str, Any]:
        print(f"🔍 Finding articles about: {state.query}")
        desired_count = self._requested_alternative_count(state.query, default=3)

        article_query = f"{state.query} tools comparison best alternatives"
        search_results = self.firecrawl.search_companies(
            article_query,
            num_results=max(6, desired_count * 3),
        )

        all_content = ""
        for result in search_results:
            url = result.get("url", "")
            scraped = self.firecrawl.scrape_company_pages(url)
            if scraped:
                all_content += scraped[:1500] + "\n\n"
            else:
                # Keep extraction grounded in Firecrawl output even if scraping fails.
                title = result.get("title", "")
                description = result.get("description", "")
                if title or description:
                    all_content += f"{title}\n{description}\n\n"

        if not all_content.strip():
            print("⚠️ Firecrawl returned no usable content for tool extraction.")
            return {"extracted_tools": []}

        messages = [
            SystemMessage(content=self.prompts.TOOL_EXTRACTION_SYSTEM),
            HumanMessage(
                content=self.prompts.tool_extraction_user(
                    state.query,
                    all_content,
                    desired_count=desired_count,
                )
            )
        ]

        try:
            response = self.llm.invoke(messages)
            tool_names = self._normalize_tool_names(response.content, state.query)
            if len(tool_names) < desired_count:
                snippet_content = "\n\n".join(
                    f"{item.get('title', '')}\n{item.get('description', '')}"
                    for item in search_results
                )
                if snippet_content.strip():
                    fallback_messages = [
                        SystemMessage(content=self.prompts.TOOL_EXTRACTION_SYSTEM),
                        HumanMessage(
                            content=self.prompts.tool_extraction_user(
                                state.query,
                                snippet_content,
                                desired_count=desired_count,
                            )
                        ),
                    ]
                    fallback_response = self.llm.invoke(fallback_messages)
                    extra_tools = self._normalize_tool_names(fallback_response.content, state.query)
                    tool_names = self._merge_unique(tool_names, extra_tools)

            if not tool_names:
                print("⚠️ No valid tool names extracted from Firecrawl content.")
                return {"extracted_tools": []}
            print(f"Extracted tools: {', '.join(tool_names[:desired_count])}")
            return {"extracted_tools": tool_names[: max(desired_count, 4)]}
        except Exception as e:
            print(e)
            return {"extracted_tools": []}

    def _analyze_company_content(self, company_name: str, content: str) -> CompanyAnalysis:
        structured_llm = self.llm.with_structured_output(CompanyAnalysis)

        messages = [
            SystemMessage(content=self.prompts.TOOL_ANALYSIS_SYSTEM),
            HumanMessage(content=self.prompts.tool_analysis_user(company_name, content))
        ]

        try:
            analysis = structured_llm.invoke(messages)
            return analysis
        except Exception as e:
            print(e)
            return CompanyAnalysis(
                pricing_model="Unknown",
                is_open_source=None,
                tech_stack=None,
                description="Failed",
                api_available=None,
                language_support=None,
                integration_capabilities=None,
            )


    def _research_step(self, state: ResearchState) -> Dict[str, Any]:
        desired_count = self._requested_alternative_count(state.query, default=3)
        extracted_tools = getattr(state, "extracted_tools", [])
        tool_names = self._normalize_tool_names(extracted_tools, state.query)
        if not tool_names:
            print("⚠️ No tools extracted from Firecrawl content. Skipping research step.")
            return {"companies": []}
        tool_names = tool_names[:desired_count]

        print(f"🔬 Researching specific tools: {', '.join(tool_names)}")

        companies = []
        for tool_name in tool_names:
            tool_search_results = self._search_tool_website_candidates(tool_name)

            if tool_search_results:
                result = self._pick_best_search_result(tool_search_results)
                if not result:
                    continue
                url = result.get("url", "")
                if not url:
                    continue

                company = CompanyInfo(
                    name=tool_name,
                    description=result.get("description") or "",
                    website=url or "",
                    pricing_model="Unknown",
                    tech_stack=[],
                    competitors=[]
                )

                scraped = self.firecrawl.scrape_company_pages(url)
                content = scraped.strip()
                if not content:
                    content = (result.get("description") or "").strip()
                if content:
                    analysis = self._analyze_company_content(company.name, content)

                    company.pricing_model = analysis.pricing_model
                    company.is_open_source = analysis.is_open_source
                    company.tech_stack = analysis.tech_stack or []
                    company.description = analysis.description or company.description
                    company.api_available = analysis.api_available
                    company.language_support = analysis.language_support or []
                    company.integration_capabilities = analysis.integration_capabilities or []

                companies.append(company)

        return {"companies": companies}

    def _search_tool_website_candidates(self, tool_name: str) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        queries = [
            f"{tool_name} official website",
            f"{tool_name} official site",
            f"{tool_name} pricing",
        ]
        for query in queries:
            results = self.firecrawl.search_companies(query, num_results=3)
            if results:
                candidates.extend(results)

        # Deduplicate by URL/title while preserving order.
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for item in candidates:
            url = (item.get("url") or "").strip()
            title = (item.get("title") or "").strip()
            key = f"{url}|{title}"
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    def _normalize_tool_names(self, raw: Any, query: str) -> list[str]:
        if isinstance(raw, str):
            candidates = raw.splitlines()
        elif isinstance(raw, list):
            candidates = [str(item) for item in raw]
        else:
            return []

        invalid_markers = (
            "no tool names extracted",
            "article content not provided",
            "not provided",
            "n/a",
            "none",
        )
        query_targets = self._query_target_keywords(query)
        exclude_terms = self._exclude_terms_for_query(query_targets)

        cleaned: list[str] = []
        for name in candidates:
            value = name.strip().lstrip("-*•").strip()
            if not value:
                continue

            # Remove simple numbering prefixes like "1. Tool"
            if ". " in value and value.split(". ", 1)[0].isdigit():
                value = value.split(". ", 1)[1].strip()

            lower = value.lower()
            if any(marker in lower for marker in invalid_markers):
                continue

            # Discard long explanatory sentences; keep concise tool names.
            if len(value.split()) > 6:
                continue

            if any(term in lower for term in exclude_terms):
                continue

            # Skip names that are very close to the target phrase in the user query.
            if any(difflib.SequenceMatcher(None, lower, target).ratio() >= 0.8 for target in query_targets):
                continue

            if value not in cleaned:
                cleaned.append(value)

        return cleaned

    def _query_target_keywords(self, query: str) -> list[str]:
        q = query.lower().strip()

        # Prefer the phrase after "to/for" for alternative-style prompts.
        target_part = q
        match = re.search(r"\b(?:to|for)\b\s+(.+)$", q)
        if match:
            target_part = match.group(1)

        tokens = re.findall(r"[a-z0-9][a-z0-9+\-_.]*", target_part)
        stop = {
            "best",
            "top",
            "alternatives",
            "alternative",
            "tools",
            "tool",
            "options",
            "option",
            "and",
            "or",
            "the",
            "a",
            "an",
            "to",
            "for",
        }

        normalized = [t for t in tokens if t not in stop and len(t) >= 3]

        # Common typo/canonical mappings.
        aliases = {
            "firbase": "firebase",
            "firsebase": "firebase",
            "gcp": "google cloud",
        }

        expanded: list[str] = []
        for token in normalized:
            expanded.append(token)
            if token in aliases:
                expanded.append(aliases[token])

        # Keep unique order.
        seen: set[str] = set()
        unique: list[str] = []
        for item in expanded:
            if item not in seen:
                seen.add(item)
                unique.append(item)
        return unique

    def _exclude_terms_for_query(self, targets: list[str]) -> set[str]:
        terms = set(targets)
        target_blob = " ".join(targets)

        if "firebase" in target_blob:
            terms.update(
                {
                    "firebase",
                    "firestore",
                    "appcheck",
                    "app check",
                    "cloud functions",
                    "realtime database",
                }
            )
        if "google cloud" in target_blob or "gcp" in target_blob:
            terms.update({"google cloud", "gcp"})

        return terms

    def _pick_best_search_result(self, results: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not results:
            return None
        with_url = [r for r in results if (r.get("url") or "").strip()]
        if not with_url:
            return None

        def score(item: dict[str, Any]) -> int:
            url = (item.get("url") or "").lower()
            points = 0
            if "wikipedia.org" in url:
                points -= 2
            if "github.com" in url:
                points -= 1
            if "docs." in url or "/docs" in url:
                points -= 1
            return points

        with_url.sort(key=score, reverse=True)
        return with_url[0]

    def _requested_alternative_count(self, query: str, default: int = 3) -> int:
        match = re.search(r"\b([2-9]|10)\b", query)
        if match:
            try:
                return max(2, min(10, int(match.group(1))))
            except ValueError:
                return default
        return default

    def _merge_unique(self, primary: list[str], secondary: list[str]) -> list[str]:
        merged = list(primary)
        seen = {item.lower() for item in primary}
        for item in secondary:
            key = item.lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
        return merged

    def _analyze_step(self, state: ResearchState) -> Dict[str, Any]:
        desired_count = self._requested_alternative_count(state.query, default=3)
        if not state.companies:
            return {
                "analysis": (
                    "No Firecrawl-backed company data was found for this query, "
                    "so recommendations were not generated."
                )
            }
        if len(state.companies) < min(desired_count, 2):
            return {
                "analysis": (
                    f"Only {len(state.companies)} Firecrawl-backed alternative(s) were found; "
                    "recommendations were skipped to avoid low-confidence output."
                )
            }

        print("Generating recommendations")

        company_data = ", ".join([
            company.json() for company in state.companies
        ])
        company_names = ", ".join([company.name for company in state.companies])

        messages = [
            SystemMessage(content=self.prompts.RECOMMENDATIONS_SYSTEM),
            HumanMessage(content=self.prompts.recommendations_user(state.query, company_data, company_names))
        ]

        response = self.llm.invoke(messages)
        return {"analysis": response.content}

    def run(self, query: str) -> ResearchState:
        initial_state = ResearchState(query=query)
        final_state = self.workflow.invoke(initial_state)
        return ResearchState(**final_state)
