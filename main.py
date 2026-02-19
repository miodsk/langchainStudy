import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_tavily import TavilySearch

load_dotenv()


tavily_client = TavilySearch(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def search_keywords(query: str) -> str:
    """当需要查询实时新闻、游戏厂商或互联网信息时调用。"""
    from tavily import TavilyClient

    result = tavily_client.search(query, max_results=10)
    # 将字典转为字符串，方便大脑阅读
    return str(result)


@tool
def search_careers(query: str) -> str:
    """当需要查询职位信息时调用。"""
    result = tavily_client.search(
        query, max_results=10, include_domains=["www.zhipin.com"]
    )


def main():
    # 2. 实例化大脑
    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0,  # 调工具时建议设为 0，防止大脑“开脑洞”
        api_key=os.getenv("DEEPSEEK_API_KEY"),
    )

    tools = [TavilySearch()]

    # 4. 组装大脑 (Agent)
    agent = create_agent(llm, tools)

    print("Hello World")
    u_input = input("请输入问题：")

    result = agent.invoke({"messages": [HumanMessage(content=u_input)]})

    print(result)


if __name__ == "__main__":
    main()
