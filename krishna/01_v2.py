#!/usr/bin/env python3

"""
📄 PDF Loading:     4.14 seconds
🔧 Text Chunking:    0.27 seconds
🧠 Index Creation:   0.02 seconds
🤖 AI Summary:       33.00 seconds
🎯 TOTAL TIME:       37.43 seconds
"""

import time
from llama_index.core import SummaryIndex
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import Settings
from dotenv import load_dotenv

load_dotenv()

# Start timing
start_time = time.time()
print(f"🚀 Starting PDF processing at {time.strftime('%H:%M:%S', time.localtime(start_time))}")

# Configure LlamaIndex settings
Settings.llm =  OpenAI(model="gpt-5-nano", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

# Load PDF
print("📄 Loading PDF document...")
load_start = time.time()
documents = SimpleDirectoryReader(
    input_files=["documents/218.pdf"],
    filename_as_id=True,
    recursive=False
).load_data()
load_time = time.time() - load_start
print(f"✅ PDF loaded in {load_time:.2f} seconds")

# Add metadata
pdf_url = "https://example.com/"
for doc in documents:
    doc.metadata.update({
        "source_url": pdf_url,
        "document_type": "PDF",
        "source_file": "218.pdf"
    })

# Create nodes
print("🔧 Creating text chunks...")
chunk_start = time.time()
splitter = SentenceSplitter(chunk_size=2048)
nodes = splitter.get_nodes_from_documents(documents)
chunk_time = time.time() - chunk_start
print(f"✅ Created {len(nodes)} chunks in {chunk_time:.2f} seconds")

# Enhance node metadata
for node in nodes:
    page_num = node.metadata.get('page_label', 'Unknown')
    node.metadata.update({
        "source_url": pdf_url,
        "page_reference": f"Page {page_num}",
        "document_section": f"218.pdf#page={page_num}",
        "citation_format": f"(218.pdf, Page {page_num})"
    })

# Create index and query engine
print("🧠 Creating embeddings and index...")
index_start = time.time()
summary_index = SummaryIndex(nodes)
summary_query_engine = summary_index.as_query_engine(
    response_mode="tree_summarize",
    use_async=True,
)
index_time = time.time() - index_start
print(f"✅ Index created in {index_time:.2f} seconds")

# Generate summary
print("🤖 Generating AI summary...")
summary_start = time.time()
response = summary_query_engine.query(
    "Generate a comprehensive one-page summary of this document. "
    "For each major point, finding, or recommendation mentioned, "
    "include a citation with the document name and page number in the format (218.pdf, Page X). "
    "Make sure to cite page numbers for all key facts, statistics, recommendations, and conclusions. "
    "Use the metadata available in the source documents to provide accurate page references. "
    "At the end, include a 'Sources' section with the document URL and page ranges covered."
)
summary_time = time.time() - summary_start
print(f"✅ Summary generated in {summary_time:.2f} seconds")

# Calculate total time
total_time = time.time() - start_time

# Output results
print("\n" + "="*60)
print("📊 SUMMARY OUTPUT")
print("="*60)
print(response)

# Output timing summary
print("\n" + "="*60)
print("⏱️  PERFORMANCE METRICS")
print("="*60)
print(f"📄 PDF Loading:     {load_time:.2f} seconds")
print(f"🔧 Text Chunking:    {chunk_time:.2f} seconds") 
print(f"🧠 Index Creation:   {index_time:.2f} seconds")
print(f"🤖 AI Summary:       {summary_time:.2f} seconds")
print(f"🎯 TOTAL TIME:       {total_time:.2f} seconds")
print(f"📊 Source: {pdf_url} | Pages: {len(documents)} | Chunks: {len(nodes)}")
print(f"⏰ Completed at {time.strftime('%H:%M:%S', time.localtime())}")