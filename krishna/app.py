#!/usr/bin/env python3

# 65: 60 seconds // 0.500 KB
# 218: 188 seconds // 4.5 MB

import gradio as gr
import os
import tempfile
import shutil
from pathlib import Path
import uuid
import urllib.parse
from llama_index.core import SummaryIndex
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import Settings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure LlamaIndex settings with OpenAI
Settings.llm = OpenAI(model="gpt-5-nano", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")


gr.set_static_paths(paths=[Path.cwd().absolute()/"static_pdfs"])

def process_pdf(pdf_file, custom_url=""):
    """
    Process uploaded PDF and generate summary with citations
    
    Args:
        pdf_file: Uploaded PDF file from Gradio
        custom_url: Optional custom URL for the document
    
    Returns:
        Tuple of (summary, metadata_info)
    """
    print(pdf_file)
    if pdf_file is None:
        return "❌ Please upload a PDF file.", ""
    
    try:
        # Get the original filename
        original_filename = Path(pdf_file.name).name
        
        # Create temporary directory for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file_path = os.path.join(temp_dir, original_filename)
            
            # Copy uploaded file to temp directory
            with open(pdf_file.name, 'rb') as src, open(temp_file_path, 'wb') as dst:
                dst.write(src.read())
            
            # Load PDF documents
            documents = SimpleDirectoryReader(
                input_files=[temp_file_path],
                filename_as_id=True,
                recursive=False
            ).load_data()

            print(f"Working URL: {temp_file_path}")
    

            if not documents:
                return "❌ No content could be extracted from the PDF.", ""
            
            # Set document URL - use temp file path for citations  
            base_url = "http://0.0.0.0:7860"
            # Use temp file path which is accessible
            temp_pdf_url = f"{base_url}/file={os.path.abspath(temp_file_path)}"
            display_url = f"[Uploaded: {original_filename}]"
            
            # Add metadata to documents
            for doc in documents:
                doc.metadata.update({
                    "source_url": temp_pdf_url,
                    "display_url": display_url,
                    "document_type": "PDF",
                    "source_file": original_filename
                })
            
            # Create nodes with sentence splitter
            splitter = SentenceSplitter(chunk_size=2048)
            nodes = splitter.get_nodes_from_documents(documents)
            
            # Enhance nodes with citation metadata
            for node in nodes:
                page_num = node.metadata.get('page_label', 'Unknown')
                # Create URL with page reference using temp file path
                page_url = f"{temp_pdf_url}#page={page_num}"
                node.metadata.update({
                    "source_url": temp_pdf_url,
                    "display_url": display_url,
                    "page_reference": f"Page {page_num}",
                    "document_section": f"{original_filename}#page={page_num}",
                    "citation_format": f"[{page_num}]({page_url})"
                })
            
            # Create summary index
            summary_index = SummaryIndex(nodes)
            
            # Create query engine
            summary_query_engine = summary_index.as_query_engine(
                response_mode="tree_summarize",
                use_async=True,
            )
            
            # Generate summary with citation instructions
            response = summary_query_engine.query(
                "Generate a comprehensive one-page summary of this document. "
                "For each major point, finding, or recommendation mentioned, "
                "include a citation as a clickable link in the format [page_number](url). "
                "Make sure to cite page numbers for all key facts, statistics, "
                "recommendations, and conclusions. "
                "Use the metadata available in the source documents to provide accurate page references. "
                "Format citations as markdown links where the page number is the link text."
            )
            
            # Format summary output
            summary_output = f"""📄 PDF SUMMARY WITH CITATIONS
{'=' * 60}

{response}
"""
            
            # Count total pages
            total_pages = len(set(
                doc.metadata.get('page_label', '') 
                for doc in documents 
                if doc.metadata.get('page_label', '').isdigit()
            ))
            
            # Format metadata output
            metadata_output = f"""📚 DOCUMENT METADATA
{'=' * 60}
Document: {original_filename}
**Direct PDF Link:** {temp_pdf_url}
**Example Citation URL:** {temp_pdf_url}#page=1
Total Pages: {total_pages if total_pages > 0 else 'N/A'}
Embeddings Created: {len(nodes)} chunks

**Test the PDF link above - copy and paste it in your browser to verify it works**
"""
            
            return summary_output, metadata_output
            
    except Exception as e:
        error_msg = f"❌ Error processing PDF: {str(e)}"
        return error_msg, ""


# Create Gradio interface
with gr.Blocks(title="PDF Summarizer with Citations", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 📄 PDF Summarizer with Citations
        
        Upload a PDF document to generate a comprehensive summary with page-level citations.
        The summarizer uses GPT-4o-mini to create intelligent summaries with accurate source references.
        """
    )
    
    with gr.Row():
        # Left Panel - Upload and Controls
        with gr.Column(scale=1):
            pdf_input = gr.File(
                label="Upload PDF Document",
                file_types=[".pdf"],
                type="filepath"
            )
            submit_btn = gr.Button("Generate Summary", variant="primary", size="lg")
            
            # Metadata in left panel  
            metadata_output = gr.Markdown(
                label="Document Metadata",
                height=300,
                show_copy_button=True
            )
            
        
        # Right Panel - Summary Output
        with gr.Column(scale=2):
            summary_output = gr.Markdown(
                label="Summary with Citations",
                height=600,
                show_copy_button=True
            )
    
    # Connect the button to the processing function
    submit_btn.click(
        fn=process_pdf,
        inputs=[pdf_input],
        outputs=[summary_output, metadata_output]
    )
    
    gr.Markdown(
        """
        ---
        **Note:** This application requires OpenAI API credentials in your `.env` file.
        Make sure you have `OPENAI_API_KEY` set before running.
        """
    )

# Launch the app
if __name__ == "__main__":
    # Get absolute path for static directory
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860,
    )