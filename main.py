from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient
import os

load_dotenv()
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def search_keywords(query: str) -> dict:
    """
    Search the web for information and return the results as a string.
    Args:
        query (str): The query to search for.
    Returns:
        dict: The search results.
    """

    return tavily_client.search(query)


llm = ChatDeepSeek(
    model="deepseek-chat", temperature=0.7, api_key=os.getenv("DEEPSEEK_API_KEY")
)
tools = [search_keywords]
agent = create_agent(llm, tools=tools)


def main():
    print("Hello World")
    user_input = input("请输入问题：")
    result = agent.invoke({"messages": HumanMessage(content=input)})
    print(result)


if __name__ == "__main__":
    main()
