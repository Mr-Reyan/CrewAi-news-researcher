import requests
from bs4 import BeautifulSoup
from crewai.tools import tool,BaseTool

class ArticleReaderTool(BaseTool):
    name: str = 'article_reader'
    description: str = (
        "Reads a news article from a URL and returns the article text."
    )
    def _run(self, url: str) -> str:

        response = requests.get(
            url,
            timeout=15,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for element in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside"
        ]):
            element.decompose()

        text = soup.get_text(separator="\n", strip=True)

        return text[:6000]