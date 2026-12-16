import asyncio
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv


load_dotenv()
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")  
async def main():
    server_url = "http://127.0.0.1:8001/sse"
  
    model = ChatOpenAI(model="qwen4-max",api_key=API_KEY,base_url=BASE_URL,extra_body={"enable_thinking":False})
    async with MCPAdapter(server_url) as adapter:
        tools = await adapter.list_tools()
        print(f"已加载工具：{[t.name for t in tools]}")
        
        agent = create_agent(model, tools)

        result = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "用 MinerU 解析 C:\\Users\\Student\\Desktop\\作业\\谢子雄20261124.pdf 的第 1 到 10 页",
                    }
                ]
            }
        )
        print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())