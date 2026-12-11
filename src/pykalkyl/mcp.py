"""Local MCP server for the handshake-based stdio protocol."""

import json
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from math import isfinite

from .random_m25 import RandomStream, using_random_stream


PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18")


class RPCError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _reject_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def _parse_float(value):
    number = float(value)
    if not isfinite(number):
        _reject_constant(value)
    return number


def _json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


class Server:
    def __init__(self, tools):
        self.tools = {definition["name"]: (definition, call) for definition, call in tools}
        self.protocol_version = None
        self.ready = False
        self._random_stream = RandomStream()

    def handle(self, message):
        if not isinstance(message, dict):
            return _error(None, -32600, "Invalid Request")
        request_id = message.get("id")
        method = message.get("method")
        if "id" in message and type(request_id) not in (int, str):
            return _error(None, -32600, "Request id must be a string or an integer")
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return _error(request_id, -32600, "Invalid Request")

        params = message.get("params", {})
        if "id" not in message:
            if (method == "notifications/initialized" and self.protocol_version is not None
                    and isinstance(params, dict)):
                self.ready = True
            return None

        try:
            if not isinstance(params, dict):
                raise RPCError(-32602, "Request params must be an object")
            result = self._request(method, params)
        except RPCError as error:
            return _error(request_id, error.code, str(error))
        except Exception as error:
            print(f"MCP request failed: {error!r}", file=sys.stderr)
            return _error(request_id, -32603, "Internal error")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _request(self, method, params):
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method not in ("tools/list", "tools/call"):
            raise RPCError(-32601, f"Unknown method: {method}")
        if not self.ready:
            raise RPCError(-32002, "Complete MCP initialization before using tools")
        if method == "tools/list":
            if "cursor" in params:
                raise RPCError(-32602, "Invalid tool list cursor")
            return {"tools": [definition for definition, _ in self.tools.values()]}
        return self._call_tool(params)

    def _initialize(self, params):
        if self.protocol_version is not None:
            raise RPCError(-32600, "MCP session is already initialized")
        protocol = params.get("protocolVersion")
        client = params.get("clientInfo")
        if (not isinstance(protocol, str) or not isinstance(params.get("capabilities"), dict)
                or not isinstance(client, dict)
                or not all(isinstance(client.get(key), str) for key in ("name", "version"))):
            raise RPCError(-32602, "initialize requires protocolVersion, capabilities and clientInfo")
        server_info = {"name": "PyKalkyl", "version": version("pykalkyl")}
        self.protocol_version = protocol if protocol in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return {"protocolVersion": self.protocol_version, "serverInfo": server_info,
                "capabilities": {"tools": {"listChanged": False}}}

    def _call_tool(self, params):
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise RPCError(-32602, "tools/call requires a tool name and an optional arguments object")
        if name not in self.tools:
            raise RPCError(-32602, f"Unknown tool: {name}")
        _, call = self.tools[name]
        try:
            with redirect_stdout(sys.stderr), using_random_stream(self._random_stream):
                result = call(arguments)
            serialized = _json(result)
        except ValueError as error:
            return {"content": [{"type": "text", "text": str(error)}], "isError": True}
        return {"content": [{"type": "text", "text": serialized}], "structuredContent": result}


def serve():
    """Read and write one UTF-8 JSON-RPC message per line until stdin closes."""
    with redirect_stdout(sys.stderr):
        from .mcp_model import TOOLS as model_tools
        from .mcp_numeric import TOOLS as numeric_tools

    server = Server((*numeric_tools, *model_tools))
    output = sys.stdout.buffer
    try:
        for line in sys.stdin.buffer:
            try:
                message = json.loads(line.decode("utf-8"), parse_constant=_reject_constant,
                                     parse_float=_parse_float)
            except (ValueError, RecursionError):
                response = _error(None, -32700, "Parse error")
            else:
                response = server.handle(message)
            if response is not None:
                output.write((_json(response) + "\n").encode("utf-8"))
                output.flush()
    except BrokenPipeError:
        return 0
    return 0
