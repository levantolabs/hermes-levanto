"""Levanto for Hermes: Sage checks risky tool calls, and Sage's decide, decide batch, extract and extract batch as tools."""

from __future__ import annotations


def register(ctx) -> None:
    from . import guard, tools

    def setting(key, default=None):
        return ctx.get_config(key, default=default)

    g = guard.Guard(setting)
    ctx.register_hook("pre_llm_call", g.on_pre_llm_call)
    ctx.register_hook("post_tool_call", g.on_post_tool_call)
    ctx.register_hook("pre_tool_call", g.on_pre_tool_call)

    decide, decide_batch, extract, extract_batch = tools.make_handlers(setting)

    def tools_on() -> bool:
        return setting("tools", True) is not False

    ctx.register_tool(name="sage_decide", toolset="levanto", schema=tools.DECIDE_SCHEMA,
                      handler=decide, check_fn=tools_on, description="Typed decisions with Levanto Sage")
    ctx.register_tool(name="sage_decide_batch", toolset="levanto", schema=tools.DECIDE_BATCH_SCHEMA,
                      handler=decide_batch, check_fn=tools_on, description="Many typed decisions in one call with Levanto Sage")
    ctx.register_tool(name="sage_extract", toolset="levanto", schema=tools.EXTRACT_SCHEMA,
                      handler=extract, check_fn=tools_on, description="Typed extraction with Levanto Sage")
    ctx.register_tool(name="sage_extract_batch", toolset="levanto", schema=tools.EXTRACT_BATCH_SCHEMA,
                      handler=extract_batch, check_fn=tools_on, description="Typed extraction from many documents with Levanto Sage")
