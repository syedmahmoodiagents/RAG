from sqlalchemy import create_engine, text
from langchain_community.utilities import SQLDatabase
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

# 1. Connect to existing SQLite database in read-only mode

engine = create_engine("sqlite:///file:company.db?mode=ro&uri=true")

db = SQLDatabase(engine)
schema = db.get_table_info()

llm = ChatOllama(model="llama3.2:1b", temperature=0)

embeddings = OllamaEmbeddings(model="nomic-embed-text")

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")

with engine.connect() as conn:
    rows = conn.execute(text("""
        SELECT customer_id, name, department,
               location, order_value, complaint
        FROM customers
    """)).mappings().all()



documents = [
    Document(
        page_content=str(dict(row)),
        metadata={"customer_id": row["customer_id"]}
    )
    for row in rows
]



vector_store = InMemoryVectorStore(embeddings)
vector_store.add_documents(documents)

print("Documents indexed:", len(documents))



question = input("\nEnter your question: ")

sql_prompt = f"""
Given the SQLite schema:

{schema}

Question: {question}

Generate only a valid SQLite SELECT query.
Do not include explanations or markdown.
"""

sql_query = llm.invoke(sql_prompt).content

sql_query = sql_query.replace("```sql", "")
sql_query = sql_query.replace("```", "").strip()

print("\nGenerated SQL:", sql_query)

sql_result = ""

try:
    if not sql_query.upper().startswith("SELECT"):
        raise ValueError("Only SELECT queries are allowed")

    sql_result = db.run(sql_query)

except Exception as e:
    print("SQL retrieval failed:", e)

print("\nSQL Result:", sql_result)

retrieved_docs = vector_store.similarity_search(question, k=5)

print("\nSemantic Results:")

for doc in retrieved_docs:
    print(doc.page_content)

customer_ids = [doc.metadata["customer_id"] for doc in retrieved_docs]

candidates = []

if customer_ids:

    placeholders = ",".join(["?"] * len(customer_ids))

    with engine.connect() as conn:
        candidates = conn.exec_driver_sql(
            f"""
            SELECT customer_id, name, department,
                   location, order_value, complaint
            FROM customers
            WHERE customer_id IN ({placeholders})
            """,
            tuple(customer_ids)
        ).mappings().all()



ranked_docs = []

if candidates:

    pairs = [(question, str(dict(row))) for row in candidates]

    scores = reranker.predict(pairs)
    ranked_docs = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:4]

print("\nReranked Results:")

for row, score in ranked_docs:
    print(dict(row), "Score:", float(score))


semantic_context = "\n".join(str(dict(row)) for row, score in ranked_docs)

prompt = f"""
Answer the question using the retrieved data.

Question:
{question}

SQL Result:
{sql_result}

Semantic Result:
{semantic_context}

Rules:
- Use only the provided data.
- Prefer correct SQL results for numerical calculations.
- Use semantic results for meaning-based questions.
- Semantic results may contain only a subset of records.
- Do not calculate complete database totals from partial results.
- Do not invent information.
- If information is insufficient, say so.
"""

answer = llm.invoke(prompt)

print("\nFinal Answer:")
print(answer.content)