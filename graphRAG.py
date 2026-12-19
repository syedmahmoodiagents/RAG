import json
import networkx as nx
from langchain_ollama import ChatOllama


llm = ChatOllama(
    model="qwen3:0.6b",
    temperature=0,
    reasoning=False
)


document = """
David works at Infosys.
Infosys is located in Bangalore.
David manages an AI Project.
Sara works on the AI Project.
Sara lives in Mumbai.
Infosys develops AI Solutions.
"""

# Extract relationships sentence by sentence

triples = []

for sentence in document.strip().splitlines():

    if not sentence.strip():
        continue

    prompt = f"""
    Extract all relationships from the given sentence.

    Represent each relationship as [subject, relationship, object].
    Preserve entity names exactly.
    Use short and meaningful relationship names.
    Do not invent information.

    Example sentence:
    John works at Google.

    Expected output:
    {{
        "triples": [
            ["John", "works_at", "Google"]
        ]
    }}

    Return only valid JSON.

    Sentence:
    {sentence}
    """

    response = llm.bind(format="json").invoke(prompt)

    result = json.loads(response.content)

    triples.extend(result["triples"])

    print("Sentence:", sentence)
    print("Extracted:", result["triples"])


print("\nAll Extracted Triples:")

for triple in triples:
    print(triple)


# Construct Knowledge Graph

graph = nx.MultiDiGraph()

for subject, relation, obj in triples:

    graph.add_edge(subject, obj, relation=relation)

print("\nGraph Entities:", list(graph.nodes))


question = "In which city does the company employing Sara's project manager reside?"


# Identify relevant entities without LLM

entities = [
    node for node in graph.nodes
    if node.lower() in question.lower()
]

print("\nRelevant Entities:", entities)


# Graph Traversal without cutoff

selected_nodes = set()

for entity in entities:
    neighbors = nx.single_source_shortest_path_length(graph.to_undirected(), entity, cutoff=4)
    # neighbors = nx.node_connected_component(graph.to_undirected(), entity) # for small documents
    selected_nodes.update(neighbors)


# Retrieve relevant subgraph

subgraph = graph.subgraph(selected_nodes)

context = "\n".join(
    f"{subject} --{data['relation']}--> {obj}"
    for subject, obj, data in subgraph.edges(data=True)
)

print("\nRetrieved Graph Context:\n", context)


# Generate final answer

prompt = f"""
Answer the question using only the graph context.

Follow the relationships step by step.
Connect intermediate entities to find the answer.
Do not invent information.
If the information is unavailable, say so.

Graph Context:
{context}

Question:
{question}

Provide a concise answer along with the relationship path.
"""

answer = llm.invoke(prompt)

print("\nFinal Answer:", answer.content)