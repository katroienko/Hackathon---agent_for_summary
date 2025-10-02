from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, send_from_directory
import os
import subprocess
import json
import logging
from threading import Thread
from queue import Queue
import sys
import base64

app_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(app_dir)
sys.path.insert(0, project_root)

from v2.query_agent import run_query
from langchain_community.chat_models import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

template_dir = os.path.join(app_dir, 'templates')
static_dir = os.path.join(app_dir, 'static')
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
UPLOAD_FOLDER = os.path.join(project_root, 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
logging.basicConfig(level=logging.INFO)

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def get_doc_output_dir(doc_name):
    return os.path.join(project_root, "v2", "output", doc_name)

@app.route('/')
def home():
    output_dir_path = os.path.join(project_root, 'v2', 'output')
    if not os.path.exists(output_dir_path):
        processed_docs = []
    else:
        # Only show documents that have a document_graph.json file
        all_dirs = [d for d in os.listdir(output_dir_path) if os.path.isdir(os.path.join(output_dir_path, d))]
        processed_docs = [d for d in all_dirs if os.path.exists(os.path.join(output_dir_path, d, 'document_graph.json'))]
    return render_template('index.html', processed_docs=processed_docs)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        parser_script_path = os.path.join(app_dir, 'document_parser.py')
        subprocess.run(['uv', 'run', parser_script_path, '--input', filepath])
        
        doc_name = os.path.splitext(file.filename)[0]
        return redirect(url_for('document_view', doc_name=doc_name))

@app.route('/doc/<doc_name>')
def document_view(doc_name):
    doc_dir = get_doc_output_dir(doc_name)
    graph_path = os.path.join(doc_dir, "document_graph.json")

    if not os.path.exists(graph_path):
        return f"Error: Document '{doc_name}' has not been processed yet or document_graph.json is missing. Please upload and process the document first.", 404

    with open(graph_path, 'r') as f:
        graph = json.load(f)
    return render_template('document.html', doc_name=doc_name, graph=graph)

@app.route('/query/<doc_name>')
def query_document(doc_name):
    query = request.args.get('query', '')
    doc_dir = get_doc_output_dir(doc_name)
    
    q = Queue()

    def stream_callback(data):
        q.put(data)

    def agent_worker():
        try:
            run_query(doc_dir, query, stream_callback)
        finally:
            q.put(None)

    thread = Thread(target=agent_worker)
    thread.start()

    def generate():
        while True:
            data = q.get()
            if data is None:
                # Send a completion event before closing
                completion = json.dumps({'type': 'done', 'data': ''})
                yield f"data: {completion}\n\n"
                break
            yield data

    return Response(generate(), mimetype='text/event-stream')

@app.route('/v2/output/<path:filepath>')
def serve_output_file(filepath):
    """Serve files from the v2/output directory (images, etc.)"""
    return send_from_directory(os.path.join(project_root, 'v2', 'output'), filepath)

@app.route('/describe-image', methods=['POST'])
def describe_image():
    try:
        data = request.json
        image_path = data.get('image_path')
        custom_prompt = data.get('custom_prompt', '').strip()

        if not image_path:
            return jsonify({'error': 'No image path provided'}), 400

        # Construct full path
        full_path = os.path.join(project_root, image_path)

        if not os.path.exists(full_path):
            return jsonify({'error': 'Image file not found'}), 404

        # Read and encode image
        with open(full_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')

        # Use custom prompt if provided, otherwise use default
        if custom_prompt:
            prompt_text = custom_prompt
        else:
            prompt_text = "Provide a detailed description of this image. Focus on the key elements, structure, and any text or data visualizations present."

        # Determine which model to use
        if os.getenv("OPENAI_API_KEY"):
            llm = ChatOpenAI(model="gpt-4o", request_timeout=30)
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                ]
            )
        else:
            # Use local Ollama model with vision capabilities
            llm = ChatOllama(model="llava:latest")
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                ]
            )

        # Get description
        response = llm.invoke([message])
        description = response.content

        # Update the document_graph.json with new description
        doc_name = image_path.split('/')[2]  # Extract doc name from path
        graph_path = os.path.join(project_root, "v2", "output", doc_name, "document_graph.json")

        with open(graph_path, 'r') as f:
            graph = json.load(f)

        # Find and update the image description
        image_id = os.path.basename(image_path).replace('.jpeg', '').replace('.jpg', '').replace('.png', '')
        for node in graph:
            if node.get('children'):
                for child in node['children']:
                    if child.get('type') == 'image' and image_id in child.get('id', ''):
                        child['description'] = description
                        break

        # Save updated graph
        with open(graph_path, 'w') as f:
            json.dump(graph, f, indent=2)

        return jsonify({'description': description})

    except Exception as e:
        logging.error(f"Error describing image: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, threaded=True, port=5555)
