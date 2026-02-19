import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    # 检查API密钥是否存在
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    print(f"API Key exists: {bool(api_key)}")

    information = """
    埃隆·里夫·马斯克（Elon Reeve Musk），1971年6月28日出生于南非行政首都比勒陀利亚，
    美国、南非、加拿大三重国籍的企业家、工程师、发明家、慈善家，特斯拉创始人兼首席执行官，
    SpaceX首席执行官兼首席技术官，SolarCity董事会主席，Twitter首席执行官，
    NeuraLink创始人，OpenAI联合创始人，美国国家工程院院士，英国皇家学会院士。
    """

    # 方法1：使用PromptTemplate（推荐）
    summary_template = """
    请根据以下信息，为埃隆·马斯克生成一个简洁的摘要：

    {information}

    请用中文回答，摘要应包含他的国籍、主要职务和重要成就。
    """

    prompt = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    # 创建ChatDeepSeek实例
    chat = ChatDeepSeek(
        api_key=api_key,
        temperature=0.7,  # 使用适中的温度以获得平衡的响应
        model="deepseek-chat",
        max_tokens=500,
    )
    # chat = ChatOllama(
    #     model="qwen3:8b",
    #     temperature=0.7,  # 使用适中的温度以获得平衡的响应
    #     base_url="http://127.0.0.1:11434",
    # )

    # 创建链 - 使用prompt和chat
    chain = prompt | chat

    # 调用链
    result = chain.invoke({"information": information})
    print("\n=== 马斯克摘要 ===\n")
    print(result.content)


if __name__ == "__main__":
    main()
