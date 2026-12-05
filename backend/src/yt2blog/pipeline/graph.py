"""The blog pipeline graph: wiring only. Build and compile it once, then run it many times.

START → ingest_video → research → tools → plan_post → write_post → assemble → END

research asks for all its web searches at once, and the ToolNode runs them in one step.
"""

from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from yt2blog.pipeline.nodes import assemble, ingest_video, plan_post, research, write_post
from yt2blog.pipeline.state import BlogState, PipelineContext, PipelineInput, PipelineOutput
from yt2blog.schemas.blog import BlogPost

INGEST_VIDEO = "ingest_video"
RESEARCH = "research"
PLAN_POST = "plan_post"
TOOLS = "tools"
WRITE_POST = "write_post"
ASSEMBLE = "assemble"

BlogGraph = CompiledStateGraph[BlogState, PipelineContext, PipelineInput, PipelineOutput]


def build_graph(search: BaseTool) -> BlogGraph:
    """Wire the nodes in order and compile the graph."""
    graph = StateGraph(
        BlogState,
        context_schema=PipelineContext,
        input_schema=PipelineInput,
        output_schema=PipelineOutput,
    )

    graph.add_node(INGEST_VIDEO, ingest_video)
    graph.add_node(RESEARCH, research)
    graph.add_node(TOOLS, ToolNode([search]))
    graph.add_node(PLAN_POST, plan_post)
    graph.add_node(WRITE_POST, write_post)
    graph.add_node(ASSEMBLE, assemble)

    graph.add_edge(START, INGEST_VIDEO)
    graph.add_edge(INGEST_VIDEO, RESEARCH)
    graph.add_edge(RESEARCH, TOOLS)
    graph.add_edge(TOOLS, PLAN_POST)
    graph.add_edge(PLAN_POST, WRITE_POST)
    graph.add_edge(WRITE_POST, ASSEMBLE)
    graph.add_edge(ASSEMBLE, END)

    return graph.compile()


def generate_blog(graph: BlogGraph, video_url: str, context: PipelineContext) -> BlogPost:
    """Run the pipeline for one video and return the finished post and its SEO data."""
    result = graph.invoke({"video_url": video_url}, context=context)
    post: BlogPost = result["post"]
    return post
