# mcp_calculator.py
from __future__ import annotations
from fastmcp import FastMCP

# Initialize the MCP Server
mcp = FastMCP("CalculatorServer")

@mcp.tool()
async def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b

@mcp.tool()
async def subtract(a: float, b: float) -> float:
    """Subtract b from a."""
    return a - b

@mcp.tool()
async def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

@mcp.tool()
async def divide(a: float, b: float) -> dict:
    """Divide a by b."""
    if b == 0:
        return {"error": "Division by zero is not allowed"}
    return {"result": a / b}

@mcp.tool()
async def modulus(a: float, b: float) -> dict:
    """Calculate the modulus (remainder) of a divided by b."""
    if b == 0:
        return {"error": "Modulo by zero is not allowed"}
    return {"result": a % b}

if __name__ == "__main__":
    # Runs the server listening over stdio
    mcp.run(transport="stdio")