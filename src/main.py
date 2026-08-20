import os

from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM, Process
from tools.web_search import web_search
from tools.article_reader import ArticleReaderTool

load_dotenv()

topic = input("What news topic do you want? ")

llm = LLM(
    model=os.getenv("OPENAI_MODEL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENROUTER_BASE_URL"),
)

article_reader = ArticleReaderTool()

analyst = Agent(
    role="News Analyst",
    goal=(
        "Analyze collected news articles and identify the most "
        "important, recent, unique, and reliable stories."
    ),
    backstory=(
        "You are an experienced news analyst. You compare multiple "
        "articles, identify the actual news events, remove duplicates "
        "and outdated stories, and rank stories based on importance."
    ),
    llm=llm,
    verbose=True
)   

researcher = Agent(
    role="News Researcher",
    goal="Find the latest and most important news articles about the user's topic",
    backstory=(
        "You are an experienced news researcher. "
        "You analyze topics carefully and provide clear, "
        "concise information."
    ),
    tools=[web_search,article_reader],
    llm=llm,
    verbose=True
)

research_task = Task(
    description=f"""
    Find the latest important news about: {topic}

    Follow these steps:

    1. Use web_search to find multiple recent articles.
    2. Identify the most relevant articles.
    3. Use article_reader on the URLs of the most important articles.
    4. Read the actual article content.
    5. Return the findings from those articles.

    For every article provide:
    - Title
    - Source
    - URL
    - Publication date if available
    - Article content
    """,

    expected_output="""
    A collection of several recent news articles with their
    URLs and extracted article content.
    """,

    agent=researcher
)

analysis_task = Task(
    description="""
    Analyze the news articles collected by the News Researcher.

    Your job is to produce the 5 most important and unique news stories.

    Follow these rules:

    1. Prefer recent articles.
    2. Reject articles that are clearly outdated for the requested topic.
    3. Do not include multiple articles covering the same underlying event.
    4. Prefer significant industry developments over minor updates.
    5. Prefer diverse sources when possible.
    6. Do not invent facts.
    7. Preserve the exact URL provided by the researcher.
    8. Do not invent URLs.
    9. If multiple articles discuss the same event, select the best
       article as the representative source.

    For each selected story provide:

    - Title
    - Source
    - Exact URL
    - Publication date
    - Main story
    - Why it matters

    Return exactly 5 stories if enough suitable articles are available.
    """,

    expected_output="""
    A ranked list of the 5 most important and unique news stories.

    Each story must contain:
    - Title
    - Source
    - Exact URL
    - Publication date
    - Main story
    - Why it matters
    """,

    agent=analyst,
    context=[research_task]
)

crew = Crew(
    agents=[researcher, analyst],
    tasks=[research_task, analysis_task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff()

print("\n========== FINAL RESULT ==========\n")
print(result)