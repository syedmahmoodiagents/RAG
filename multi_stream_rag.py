
import re
import base64
import pymupdf
import streamlit as st

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever



st.set_page_config(
    page_title="Multimodal Hybrid RAG",
    layout="wide"
)

st.title("Multimodal Hybrid RAG")

uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

if uploaded_file is None:
    st.info("Please upload multimodal_rag_test.pdf")
    st.stop()


vision_model = ChatOllama(
    model="llava-phi3", temperature=0,
    num_ctx=4096, num_predict=512, num_gpu=0, keep_alive=0
)

embeddings = OllamaEmbeddings(model="all-minilm", keep_alive=0)

llm = ChatOllama(
    model="qwen3:0.6b", temperature=0, reasoning=False,
    num_ctx=4096, num_predict=512, num_gpu=0, keep_alive=0
)


# PDF PROCESSING AND INDEXING

# @st.cache_resource(max_entries=1)

def process_pdf(pdf_bytes):

    docs = []
    page_images = {}

    progress = st.progress(0)
    status = st.empty()

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:

        total_pages = len(pdf)

        for page_number, page in enumerate(pdf, 1):

            status.write(f"Processing page {page_number}/{total_pages}")

            
            # NORMAL TEXT EXTRACTION

            text = page.get_text().strip()

            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"page": page_number, "modality": "Native Text"}
                    )
                )

            
            # DETECT VISUAL CONTENT
            
            images = page.get_image_info()
            drawings = page.get_drawings()

            has_visual_content = (bool(images) or bool(drawings) or not text)

            
            # RENDER PDF PAGE AS IMAGE

            pix = page.get_pixmap(dpi=150, alpha=False)

            image_bytes = pix.tobytes("png")

            page_images[page_number] = image_bytes

            
            # IMAGE UNDERSTANDING

            if has_visual_content:

                image_base64 = base64.b64encode(image_bytes).decode("utf-8")

                message = HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": """
                            Carefully analyze this PDF page.

                            1. Transcribe readable text in images.
                            2. Preserve exact numbers and codes.
                            3. Describe photographs and diagrams.
                            4. Explain flowchart steps in order.
                            5. Extract chart labels and values.
                            6. Extract readable table information.

                            Do not invent missing information.
                            Clearly mention unreadable content.
                            """
                        },
                        {
                            "type": "image_url",
                            "image_url": ("data:image/png;base64," + image_base64)
                        }
                    ]
                )

                description = vision_model.invoke([message]).content

                if (isinstance(description, str) and description.strip()):

                    docs.append(
                        Document(
                            page_content=description,
                            metadata={"page": page_number, "modality": "Visual Content"}
                        )
                    )

            progress.progress(page_number / total_pages)

    status.write("PDF extraction completed.")

    
    # CHUNKING

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No content extracted from PDF.")

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = str(i)

    
    # DENSE INDEXING

    status.write("Creating semantic index...")

    vector_store = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)

    semantic_retriever = vector_store.as_retriever(search_kwargs={"k": min(5, len(chunks))})

    
    # SPARSE INDEXING - BM25

    status.write("Creating BM25 index...")

    keyword_retriever = BM25Retriever.from_documents(
        chunks,
        preprocess_func=lambda text: re.findall(r"\w+(?:-\w+)*", text.lower())
    )

    keyword_retriever.k = min(5, len(chunks))

    
    # RECIPROCAL RANK FUSION
    
    hybrid_retriever = EnsembleRetriever(
        retrievers=[semantic_retriever, keyword_retriever],
        weights=[0.5, 0.5],
        id_key="chunk_id"
    )

    status.empty()
    progress.empty()

    return (hybrid_retriever, chunks, docs, page_images)



# PROCESS UPLOADED PDF

try:

    with st.spinner("Processing multimodal PDF..."):
        (hybrid_retriever, chunks, extracted_docs, page_images) = process_pdf(uploaded_file.getvalue())

except Exception as e:

    st.error(f"Document processing failed: {e}")
    st.stop()


st.success(
    f"{uploaded_file.name} indexed successfully."
)



# DOCUMENT STATISTICS

text_count = sum(doc.metadata["modality"] == "Native Text" for doc in extracted_docs)

visual_count = sum(doc.metadata["modality"] == "Visual Content" for doc in extracted_docs)

col1, col2, col3, col4 = st.columns(4)

col1.metric("PDF Pages", len(page_images))
col2.metric("Text Documents", text_count)
col3.metric("Visual Documents", visual_count)
col4.metric("Total Chunks", len(chunks))


# STREAMLIT TABS

tab1, tab2, tab3 = st.tabs(["Chat with PDF", "Extracted Content", "Document Preview"])



# RAG QUESTION ANSWERING

with tab1:

    question = st.text_input(
        "Ask a question about the PDF:"
    )

    if st.button("Search") and question.strip():

        with st.spinner("Retrieving relevant chunks..."):
            retrieved_docs = hybrid_retriever.invoke(question)[:5]

        
        # CONTEXT PREPARATION

        context = "\n\n".join(

            f"Page: {doc.metadata['page']}\n"
            f"Modality: {doc.metadata['modality']}\n"
            f"Content: {doc.page_content}"

            for doc in retrieved_docs
        )

        
        # PROMPT

        system_content = f"""
        Answer strictly using the context below.

        The context contains native PDF text and
        descriptions extracted from visual content.

        Preserve exact numbers, identifiers and codes.
        Mention relevant page numbers.

        If information is unavailable, say so.
        Do not invent information.

        <context>
        {context}
        </context>
        """

        prompt = [
            SystemMessage(content=system_content),
            HumanMessage(content=question)
        ]

        
        # ANSWER GENERATION

        with st.spinner("Generating answer..."):

            response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)

        
        # RETRIEVED CHUNKS
        
        with st.expander("Retrieved Hybrid Context"):

            for i, doc in enumerate(
                retrieved_docs, 1
            ):

                st.write(f"**Rank: {i}**")

                st.write(
                    f"Page: {doc.metadata['page']}"
                )

                st.write(
                    f"Modality: {doc.metadata['modality']}"
                )

                st.write(doc.page_content)

                st.divider()

        
        # ORIGINAL SOURCE PAGES
        
        with st.expander("Original Source Pages"):

            relevant_pages = sorted({
                doc.metadata["page"]
                for doc in retrieved_docs
            })

            for page_number in relevant_pages:

                st.image(
                    page_images[page_number],
                    caption=f"Source Page {page_number}",
                    width=600
                )



# DISPLAY EXTRACTED CONTENT

with tab2:

    st.subheader("Extracted Text and Visual Content")

    for doc in extracted_docs:

        page_number = doc.metadata["page"]
        modality = doc.metadata["modality"]

        with st.expander(
            f"Page {page_number} | {modality}"
        ):

            st.write(doc.page_content)



# ORIGINAL PDF PREVIEW

with tab3:

    selected_page = st.selectbox(
        "Select PDF page",
        options=list(page_images.keys())
    )

    st.image(
        page_images[selected_page],
        caption=f"PDF Page {selected_page}",
        width=700
    )
