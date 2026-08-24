# graph.py
# LangGraph StateGraph 조립
# 노드: coordinator -> analyst / rag_seeker / supervisor -> verifier -> END

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph

from agents import analyst, coordinator, rag_seeker, supervisor, verifier
from config import AGENT_RECURSION_LIMIT, OUTPUT_DIR
from state import DiagnosisState

from langgraph.checkpoint.memory import MemorySaver

_memory_saver = MemorySaver()
_graph = None


def build_graph():
    builder = StateGraph(DiagnosisState)
    builder.add_node("coordinator", coordinator)
    builder.add_node("analyst",     analyst)
    builder.add_node("rag_seeker",  rag_seeker)
    builder.add_node("supervisor",  supervisor)
    builder.add_node("verifier",    verifier)
    builder.add_edge(START, "coordinator")
    return builder.compile(checkpointer=_memory_saver)


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def make_run_config(thread_id: str) -> dict:
    return {
        "configurable":    {"thread_id": thread_id},
        "recursion_limit": AGENT_RECURSION_LIMIT,
    }
