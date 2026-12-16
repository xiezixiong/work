import asyncio
from mcp.server.mcpserver import MCPServer
from mineru.parser import MinerUApiParser

mcp_server = MCPServer(name="mineru-mcp")


@mcp_server.tool()
async def parse_pdf(pdf_path: str, page_range: str = "1-20") -> str:
    parser = MinerUApiParser(
        api_url="http://127.0.0.1:8000",
        tier="basic",
        include_images=True,
    )
    result = await parser.parse_async(
        pdf_path,
        page_range=page_range,
        cancel_on_cancel=True,
    )
    return result.markdown()


if __name__ == "__main__":
    mcp_server.run(transport="sse", host="0.0.0.0", port=8001)