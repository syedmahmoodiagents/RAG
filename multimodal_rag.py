
import re
import base64
import pymupdf
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


vision_model = ChatOllama(
    model="llava-phi3", temperature=0,
    num_ctx=4096, num_predict=512, num_gpu=0,keep_alive=0
)

embeddings = OllamaEmbeddings(model="all-minilm", keep_alive=0)

llm = ChatOllama(
    model="qwen3:0.6b", temperature=0, reasoning=False, 
    num_gpu=0, num_ctx=4096, keep_alive=0
)

pdf = pymupdf.open("multimodal_rag_test.pdf")

docs = []
Path("source_pages").mkdir(exist_ok=True)


# MULTIMODAL EXTRACTION

for page_number, page in enumerate(pdf, 1):
    print(f"\nProcessing Page {page_number}")

    # Extract normal text
    text = page.get_text().strip()

    if text:
        docs.append(
            Document(
                page_content=text,
                metadata={"page": page_number, "modality": "Native Text"}
            )
        )

        print("Native text extracted")


    # Detect images and drawings

    images = page.get_image_info()
    drawings = page.get_drawings()

    # Convert page into an image

    pix = page.get_pixmap(dpi=150, alpha=False)
    image_bytes = pix.tobytes("png")

    pix.save(f"source_pages/page_{page_number}.png")


    # Process visual content

    if images or drawings or not text:
        print("Analyzing visual content...")

        image_base64 = base64.b64encode(image_bytes).decode("utf-8") # text out of image

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": """
                    Analyze this PDF page.

                    Transcribe readable text in images.
                    Preserve exact numbers and codes.
                    Describe diagrams and photographs.
                    Explain flowchart steps in order.
                    Extract chart labels and values.
                    Extract readable table information.

                    Do not invent unreadable information.
                    """
                },
                {
                    "type": "image_url",
                    "image_url": f"data:image/png;base64,{image_base64}"
                }
            ]
        )

        description = vision_model.invoke([message]).content

        if isinstance(description, str) and description.strip():

            docs.append(
                Document(
                    page_content=description,
                    metadata={"page": page_number, "modality": "Visual Content"}
                )
            )

            print("Visual content extracted")

pdf.close()

# print(docs)
# DISPLAY EXTRACTED CONTENT
################################################## 

for doc in docs:

    print("\nPage:", doc.metadata["page"])
    print("Modality:", doc.metadata["modality"])
    print(doc.page_content)
    print("-" * 50)


splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

chunks = splitter.split_documents(docs)

if not chunks:
    raise ValueError("No content extracted from PDF")

for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = str(i)

print("\nTotal chunks:", len(chunks))


vector_store = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)

k = min(5, len(chunks))

semantic_retriever = vector_store.as_retriever(search_kwargs={"k": k})

# BM25 KEYWORD INDEXING

keyword_retriever = BM25Retriever.from_documents(
    chunks,
    preprocess_func=lambda text: re.findall(r"\w+(?:-\w+)*", text.lower())
)

keyword_retriever.k = k


hybrid_retriever = EnsembleRetriever(
    retrievers=[semantic_retriever, keyword_retriever],
    weights=[0.5, 0.5],
    id_key="chunk_id"
)

print("\nMultimodal Hybrid Index Ready!")


while True:

    question = input("\nAsk a question: ").strip()
    # question = "what is the document all about"

    if question.lower() == "exit":
        break

    if not question:
        continue


    # Hybrid retrieval

    retrieved_docs = hybrid_retriever.invoke(question)[:k]

    # Prepare context

    context = "\n\n".join(
        f"Page: {doc.metadata['page']}\n"
        f"Modality: {doc.metadata['modality']}\n"
        f"{doc.page_content}"

        for doc in retrieved_docs
    )


    # Display retrieved context

    print("\nRETRIEVED CONTEXT:")
    print(context)


    # Prepare prompt

    prompt = [
        SystemMessage(
            content=f"""
            Answer strictly using the context below.

            Preserve exact numbers and codes.
            Mention relevant page numbers.
            Do not invent information.
            If information is unavailable, say so.

            Context:
            {context}
            """
        ),
        HumanMessage(content=question)
    ]


    # Generate answer

    response = llm.invoke(prompt)

    print("\nANSWER:")
    print(response.content)


    # Display original source page paths

    print("\nRETRIEVED SOURCE PAGES:")

    source_pages = sorted({doc.metadata["page"] for doc in retrieved_docs})

    for page_number in source_pages:

        print(f"source_pages/page_{page_number}.png")
