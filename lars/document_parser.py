import argparse
import json
import os
import base64
import sys
# Add project root to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from langchain_community.chat_models import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from image_extractor import extract_images
from v2.utils import setup_logger
from dotenv import load_dotenv
import fitz  # PyMuPDF

load_dotenv()

def get_vision_llm():
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o", max_tokens=1024)
    else:
        return ChatOllama(model="gemma3:12b")

def get_doc_output_dir(pdf_path):
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    return os.path.join("v2", "output", base_name)

def parse_document_structure(pdf_path, start_page_images=1, logger=None):
    if logger is None:
        doc_name = os.path.splitext(os.path.basename(pdf_path))[0]
        logger = setup_logger(doc_name, 'parser')

    doc = fitz.open(pdf_path)
    toc = doc.get_toc()
    graph = []

    if not toc:
        logger.error("Table of Contents not found. Cannot build document graph.")
        return graph

    logger.info("Building document graph from Table of Contents...")
    for i, (level, title, page) in enumerate(toc):
        start_page = page - 1
        end_page = doc.page_count
        if i + 1 < len(toc):
            end_page = toc[i+1][2] - 1 if toc[i+1][2] > page else page
        content = ""
        for page_num in range(start_page, end_page):
            content += doc.load_page(page_num).get_text()
        graph.append({
            "id": f"text_{i}",
            "level": level,
            "title": title,
            "page": page,
            "content": content,
            "children": []
        })

    images_output_dir = os.path.join(get_doc_output_dir(pdf_path), "images")
    logger.info(f"Extracting images from page {start_page_images} onwards...")
    image_paths = extract_images(pdf_path, start_page=start_page_images, output_dir=images_output_dir, min_size_kb=10)

    if image_paths:
        logger.info("Initializing multimodal model...")
        chat = get_vision_llm()
        logger.info("Generating image descriptions...")
        for img_path in image_paths:
            page_num = int(os.path.basename(img_path).split('_')[1])
            with open(img_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

            message = HumanMessage(content=[
                {"type": "text", "text": "Describe this image in detail."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded_string}"}},
            ])

            res = chat.invoke([message])

            # Find the parent node (section) for this image
            parent_node = next((node for node in reversed(graph) if node['page'] <= page_num), None)
            if parent_node:
                parent_node['children'].append({
                    "id": f"image_{page_num}_{os.path.basename(img_path)}",
                    "type": "image",
                    "page": page_num,
                    "path": img_path,
                    "description": res.content
                })
                logger.info(f"Described image: {os.path.basename(img_path)}")

    return graph

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract document structure and content from a PDF.")
    parser.add_argument("--input", required=True, help="Path to the PDF file.")
    parser.add_argument("--start-page-images", type=int, default=1, help="The page number to start extracting images from.")
    args = parser.parse_args()

    doc_name = os.path.splitext(os.path.basename(args.input))[0]
    logger = setup_logger(doc_name, 'parser')

    logger.info(f"Starting document parsing for: {args.input}")
    graph = parse_document_structure(args.input, args.start_page_images, logger)

    if not graph:
        logger.error("Failed to build document graph. Exiting.")
        sys.exit(1)

    output_dir = get_doc_output_dir(args.input)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    graph_path = os.path.join(output_dir, "document_graph.json")
    with open(graph_path, 'w') as f:
        json.dump(graph, f, indent=2)
    logger.info(f"Document graph saved to {graph_path}")
    logger.info(f"Parsing complete! Found {len(graph)} sections.")
