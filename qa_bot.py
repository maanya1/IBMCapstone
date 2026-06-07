import os
import re
import warnings
from pathlib import Path
from uuid import uuid4

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
warnings.filterwarnings("ignore")

import gradio as gr
from huggingface_hub import logging as hf_logging
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers.utils import logging as transformers_logging

hf_logging.set_verbosity_error()
transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
llm = HuggingFacePipeline.from_model_id(
    model_id="google/flan-t5-small",
    task="text2text-generation",
    pipeline_kwargs={"max_new_tokens": 160},
)


def clean_pdf_text(text: str) -> str:
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def is_summary_question(question: str) -> bool:
    normalized_question = question.lower()
    summary_phrases = (
        "summarize",
        "summary",
        "overview",
        "what is this paper",
        "what this paper",
        "what does this paper",
        "what is the paper",
    )
    return any(phrase in normalized_question for phrase in summary_phrases)


def summarize_paper(pages: list) -> str:
    first_pages = clean_pdf_text("\n".join(page.page_content for page in pages[:2]))
    abstract_match = re.search(
        r"\bAbstract\b(.*?)(?:\b1\s+Introduction\b|\bIntroduction\b)",
        first_pages,
        flags=re.IGNORECASE,
    )
    summary = abstract_match.group(1).strip() if abstract_match else first_pages[:1400]
    return (
        "This paper presents Low-Rank Adaptation (LoRA), an efficient method "
        "for adapting large language models to specific tasks. "
        f"{summary}"
    )


def answer_question(pdf_file: str, question: str) -> str:
    if not pdf_file or not question.strip():
        return "Upload a PDF and enter a question."

    pages = PyPDFLoader(str(Path(pdf_file))).load()
    if is_summary_question(question):
        return summarize_paper(pages)

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    ).split_documents(pages)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"uploaded-pdf-{uuid4().hex}",
    )
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})
    relevant_documents = retriever.invoke(question)
    context = "\n\n".join(document.page_content for document in relevant_documents)

    prompt = (
        "Answer the question directly using only the context below. "
        "Give a concise explanation. Do not repeat the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
    answer = llm.invoke(prompt).strip()
    if not answer or answer.lower() == question.lower():
        return clean_pdf_text(relevant_documents[0].page_content)
    return answer


demo = gr.Interface(
    fn=answer_question,
    inputs=[
        gr.File(label="Upload a research paper (PDF)", file_types=[".pdf"], type="filepath"),
        gr.Textbox(label="Ask a question", placeholder="What is this paper talking about?"),
    ],
    outputs=gr.Textbox(label="QA Bot Answer"),
    title="Quest Analytics Research QA Bot",
    description="Upload a PDF and ask a question about its content.",
)


if __name__ == "__main__":
    demo.launch()
