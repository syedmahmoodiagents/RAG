import json
import networkx as nx
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:0.6b", temperature=0, reasoning=False, format="json")

document = """
David works at Infosys.
Infosys is located in Bangalore.
David manages an AI Project.
Sara works on the AI Project.
Sara lives in Mumbai.
Infosys develops AI Solutions.
"""

# Extract entities and relationships

# prompt = """
# Extract all relationships from the following text.

# Return only JSON in this format:

# {
#     "triples": [
#         ["subject", "relationship", "object"]
#     ]
# }

# Use consistent entity names.
# Do not invent information.

# Text:
# """ + document

prompt = f"""
You are a Knowledge Graph extraction assistant.

Extract entities and their relationships from the given document.

Instructions:
- Represent each relationship as [subject, relationship, object].
- Use consistent entity names throughout.
- Use short and meaningful relationship names.
- Extract only information explicitly stated in the document.
- Avoid duplicate relationships.
- Do not assume or invent information.
- Return only valid JSON without any additional explanation.

Expected JSON format:

{{
    "triples": [
        ["subject", "relationship", "object"]
    ]
}}

Example:
"Ahmed works at Infosys."

Output:
{{
    "triples": [
        ["Ahmed", "works_at", "Infosys"]
    ]
}}

Document:
{document}
"""

response = llm.invoke(prompt)
triples = json.loads(response.content)["triples"]

print("\nExtracted Triples:")

for triple in triples:
    print(triple)

# Create Knowledge Graph

graph = nx.MultiDiGraph()

for subject, relation, obj in triples:
    graph.add_edge(subject, obj, relation=relation)

print("\nEntities:", list(graph.nodes))


question = "In which city does the company employing Sara's project manager reside?"

# 6. Identify relevant entities

prompt = f"""
Identify entities relevant to the question
from the given list of entities.

Entities: {list(graph.nodes)}

Question: {question}

Return JSON with an "entities" list.
Use exact entity names from the list.
"""

response = llm.invoke(prompt)

entities = json.loads(response.content)["entities"]

print("\nRelevant Entities:", entities)

# Retrieve connected information (2 hops)

selected_nodes = set()

for entity in entities:

    if entity in graph:

        neighbors = nx.single_source_shortest_path_length(
            graph.to_undirected(),
            entity,
            cutoff=2
        )

        selected_nodes.update(neighbors)

subgraph = graph.subgraph(selected_nodes)

context = "\n".join(
    f"{subject} --{data['relation']}--> {obj}"
    for subject, obj, data in subgraph.edges(data=True)
)

print("\nRetrieved Graph Context:\n", context)


answer_llm = ChatOllama(
    model="qwen3:0.6b",
    temperature=0,
    reasoning=False
)

prompt = f"""
Answer the question using only the graph context.
If the information is unavailable, say so.

Graph Context:
{context}

Question:
{question}
"""

answer = answer_llm.invoke(prompt)

print("\nFinal Answer:", answer.content)