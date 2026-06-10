from agent_builder import graph_builder


query = "How do I patch the recent CVE-2026-55432 buffer overflow vulnerability in Nginx?"
# query = "How do I patch the CVE-2025-64712 Path Traversal vulnerability in Python?"
# query = "Tell me about Nginx Web Server Configurations"


graph = graph_builder()

config = {
    "configurable":{
        "thread_id":"2"
    }
}

response = graph.invoke({"messages": [query]},config = config) #type:ignore
print(response["messages"])

