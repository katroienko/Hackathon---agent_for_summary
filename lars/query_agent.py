import argparse
import json
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from langchain_community.llms import Ollama
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.callbacks.base import BaseCallbackHandler
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv
from v2.utils import setup_logger
from v2.curl_logger import setup_curl_logger, log_openai_curl, log_ollama_curl

load_dotenv()

class CurlLoggingCallback(BaseCallbackHandler):
    def __init__(self, logger):
        self.logger = logger
    def on_llm_start(self, serialized, prompts, **kwargs):
        model = kwargs.get("invocation_params", {}).get("model", "unknown")
        prompt = prompts[0]
        if "openai" in serialized.get("id", [])[-1].lower():
            messages = [{"role": "user", "content": prompt}]
            log_openai_curl(self.logger, model, messages)
        else:
            log_ollama_curl(self.logger, model, prompt)
        self.logger.info("# --- LLM Response Stream ---")
    def on_llm_new_token(self, token, **kwargs):
        self.logger.info(token)
    def on_llm_end(self, response, **kwargs):
        self.logger.info("# ---------------------------")

def get_llm(logger, curl_logger):
    callback = CurlLoggingCallback(curl_logger)
    if os.getenv("OPENAI_API_KEY"):
        logger.info("Using OpenAI model for synthesis.")
        return ChatOpenAI(model="gpt-4o", callbacks=[callback], streaming=True, request_timeout=20)
    else:
        logger.info("Using local Ollama model for synthesis.")
        return Ollama(model="kimi-k2:1t-cloud", callbacks=[callback])

def load_document_graph(doc_dir):
    graph_path = os.path.join(doc_dir, "document_graph.json")
    with open(graph_path, 'r') as f:
        return json.load(f)

def navigate_graph(graph, query, logger):
    relevant_nodes = []
    query_keywords = query.lower().split()
    for node in graph:
        hits = 0
        node_text = (node['title'] + " " + node['content']).lower()
        for keyword in query_keywords:
            hits += node_text.count(keyword)
        for child in node.get('children', []):
            if child.get('type') == 'image':
                image_text = child.get('description', '').lower()
                for keyword in query_keywords:
                    hits += image_text.count(keyword)
        if hits > 0:
            content_length = len(node_text)
            density = (hits / content_length) * 1000 if content_length > 0 else 0
            score = hits + density
            relevant_nodes.append({"node": node, "score": score})
    if relevant_nodes:
        return sorted(relevant_nodes, key=lambda x: x['score'], reverse=True)
    return relevant_nodes

def run_query(doc_dir, query, stream_callback, max_context_chars=9999):
    doc_name = os.path.basename(doc_dir)
    logger = setup_logger(doc_name, 'query_thread')
    curl_logger = setup_curl_logger(doc_name)
    try:
        logger.info("Loading document graph...")
        graph = load_document_graph(doc_dir)
        logger.info("Navigating graph...")
        relevant_nodes = navigate_graph(graph, query, logger)

        sources_header = json.dumps({'type': 'stdout', 'data': '--- Sources ---\n'})
        answer_header = json.dumps({'type': 'stdout', 'data': '--- Answer ---\n'})

        if not relevant_nodes:
            stream_callback(f"data: {sources_header}\n\n")
            stream_callback(f"data: {answer_header}\n\n")
            no_info = json.dumps({'type': 'stdout', 'data': 'No relevant information found.'})
            stream_callback(f"data: {no_info}\n\n")
            return

        context = ""
        sources = []
        for item in relevant_nodes[:3]:
            node = item['node']
            section_text = f"From Section: {node['title']} (Page {node['page']})\n{node['content']}\n\n"

            # Check if adding this section would exceed the limit
            if len(context) + len(section_text) > max_context_chars:
                # Truncate to fit within limit
                remaining_chars = max_context_chars - len(context)
                if remaining_chars > 100:  # Only add if we have reasonable space left
                    context += section_text[:remaining_chars] + "... [truncated]"
                    sources.append(f"Section: '{node['title']}', Page: {node['page']} (truncated)")
                break

            context += section_text
            sources.append(f"Section: '{node['title']}', Page: {node['page']}")

        logger.info(f"Context size: {len(context)} chars (limit: {max_context_chars})")
        logger.info(f"Using {len(sources)} source(s)")

        stream_callback(f"data: {sources_header}\n\n")
        for source in sources:
            source_data = json.dumps({'type': 'stdout', 'data': f'- {source}\n'})
            stream_callback(f"data: {source_data}\n\n")
        
        stream_callback(f"data: {answer_header}\n\n")

        llm = get_llm(logger, curl_logger)
        prompt = PromptTemplate(template="Context:\n{context}\n\nQuestion: {question}\nAnswer:", input_variables=["context", "question"])
        chain = prompt | llm

        for chunk in chain.stream({"context": context, "question": query}):
            content = chunk if isinstance(chunk, str) else chunk.content
            chunk_data = json.dumps({'type': 'stdout', 'data': content})
            stream_callback(f"data: {chunk_data}\n\n")

        # Generate follow-up questions
        followup_header = json.dumps({'type': 'stdout', 'data': '\n\n--- Follow-up Questions ---\n'})
        stream_callback(f"data: {followup_header}\n\n")

        followup_prompt = PromptTemplate(
            template="Based on this context and the question that was asked, generate 3 relevant follow-up questions that would help deepen understanding.\n\nContext:\n{context}\n\nOriginal Question: {question}\n\nGenerate exactly 3 follow-up questions, one per line, each starting with a number (1., 2., 3.):",
            input_variables=["context", "question"]
        )
        followup_chain = followup_prompt | llm

        for chunk in followup_chain.stream({"context": context, "question": query}):
            content = chunk if isinstance(chunk, str) else chunk.content
            chunk_data = json.dumps({'type': 'followup', 'data': content})
            stream_callback(f"data: {chunk_data}\n\n")

    except Exception as e:
        logger.error(f"An error occurred in query thread: {e}", exc_info=True)
        error_data = json.dumps({'type': 'stderr', 'data': f'An unexpected error occurred: {e}'})
        stream_callback(f"data: {error_data}\n\n")
