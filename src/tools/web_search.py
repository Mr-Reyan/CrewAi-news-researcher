from crewai.tools import tool
from tavily import TavilyClient
import os


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web for recent news and return multiple articles."""

    client = TavilyClient(
        api_key=os.getenv("TAVILY_API_KEY")
    )

    response = client.search(
        query=query,
        search_depth="advanced",
        topic="news",
        max_results=5,
        include_answer=False,
    )

    results = []

    for i, result in enumerate(response.get("results", []), start=1):
        content = result.get("content", "")

        content = content[:800]
        results.append(
            f"""
ARTICLE {i}
Title: {result.get("title", "N/A")}
URL: {result.get("url", "N/A")}
Published: {result.get("published_date", "N/A")}
Content: {content}
"""
        )

    return "\n".join(results)