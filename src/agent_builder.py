from typing import Annotated, TypedDict, Any, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from RAG.retrieve import RAGSearch
from langchain_tavily import TavilySearch
from langchain.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field



load_dotenv()

class State(TypedDict):
    messages: Annotated[list, add_messages]
    retrieved_context: Any
    grader_decision: str  
    query_checker_decision: str 
    tavily_retry_count: int


def graph_builder():
    
    def internal_cve_policy_search(state: State) -> Any:
        """Use for company policies or CVE fix pairs dated up to and including 2025.
            Do NOT use for breaking news or CVEs after 2025."""
        
        query = state["messages"][0].content
        retriever = RAGSearch(collection_name="CVE_fix_pairs", persist_dir="../chroma_store")
        docs = retriever.retrieve_docs(query=query)
        return {"retrieved_context": [docs]}
    
    def tavily_latest_search(state: State) -> Any:
        """Use ONLY for the latest CVE issues, real-time threats, or when internal search fails."""

        query = state["messages"][0].content

        tavily_search = TavilySearch(
            max_results=3,
            topic="general",
            search_depth="advanced",
            start_date="2026-01-01"
        )

        search_results = tavily_search.invoke({"query": query})
        print("[DEBUG]", search_results)
        
        return {
            "retrieved_context": [search_results],
            "tavily_retry_count": state.get("tavily_retry_count", 0) + 1
        }

    # tools = [internal_cve_policy_search, tavily_latest_search] last_tool_message


    llm = init_chat_model("groq:llama-3.3-70b-versatile")

    # Pydantic Schema for Structured query_checker Output
    class QueryContext(BaseModel):
        binary_score: Literal["rag", "tavily"] = Field(
            description="Which tool should be called to retrieve relevant context to the user query? 'rag' or 'tavily'"
        )

    def query_checker(state: State):
        user_query = state["messages"][0].content
        structured_grader = llm.with_structured_output(QueryContext)
        prompt = f""" Decide which retrieval source should answer this query.
            Use:
            - RAG -> historical CVEs up to 2025, and company policies.
            - Tavily -> latest threats, current CVEs, breaking cybersecurity news, etc.

            Query:
            {user_query}
            """
        result = structured_grader.invoke(prompt)
        return {"query_checker_decision": result.binary_score} #type:ignore

    
    # Pydantic Schema for Structured Grader Output
    class GradeContext(BaseModel):
        binary_score: Literal["yes", "no"] = Field(
            description="Are the tool results relevant to the user query? 'yes' or 'no'"
        )

    def relevance_grader(state: State):
        user_query = state["messages"][0].content
        context = state["retrieved_context"]
        structured_grader = llm.with_structured_output(GradeContext)
        prompt = f"Query: {user_query}\n\nRetrieved Data: {context} \n Is this useful?"
        result = structured_grader.invoke(prompt)
        print("[DEBUG]", result)
        return {"grader_decision": result.binary_score} #type:ignore
    
    def final_generator(state: State):
        user_query = state["messages"][0].content
        context = state["retrieved_context"]
        response = llm.invoke(f"Context: {context}\n\nAnswer this: {user_query}")
        return {"messages": [response]}



    builder = StateGraph(State)
    builder.add_node("query_checker", query_checker)
    builder.add_node("rag_search", internal_cve_policy_search)
    builder.add_node("fallback_tavily_search", tavily_latest_search)
    builder.add_node("relevance_grader", relevance_grader)
    builder.add_node("generator", final_generator)

    ### ----- Custom conditional edges ----- ###
    ## query_checker to tools
    def tool_selection(state: State) -> Literal["route_to_rag", "route_to_tavily"]:
        if state["query_checker_decision"].lower() == "rag": 
            return "route_to_rag"
        return "route_to_tavily"
    
    ## grader node to tools or generator
    def grader_decision(state: State) -> Literal["route_to_generator", "route_to_tavily", "route_to_end"]:
        if state["grader_decision"].lower() == "yes": 
            return "route_to_generator"
        if state.get("tavily_retry_count", 0) > 1:
            return "route_to_end"
        return "route_to_tavily"



    builder.add_edge(START, "query_checker")
    builder.add_conditional_edges(
        "query_checker",         # Source node
        tool_selection,      # Decision maker function
        {
            "route_to_rag": "rag_search",
            "route_to_tavily": "fallback_tavily_search",
            "route_to_end": END
        }
    )

    builder.add_edge("rag_search", "relevance_grader")
    builder.add_edge("fallback_tavily_search", "relevance_grader")
    builder.add_conditional_edges(
        "relevance_grader",         # Source node
        grader_decision,      # Decision maker function
        {
            "route_to_generator": "generator",
            "route_to_tavily": "fallback_tavily_search"
        }
    )

    builder.add_edge("generator", END)




    graph = builder.compile()

    print("[INFO] successfully built the graph:", graph)

    return graph