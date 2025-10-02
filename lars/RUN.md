# Installation and Running Guide

## Prerequisites

- Python 3.8+
- `uv` package manager (or pip)
- Ollama (optional, for local models) or OpenAI API key

## Installation

1. Install dependencies:

```bash
pip install -r ../requirements.txt
```

Or using `uv`:

```bash
uv pip install -r ../requirements.txt
```

## Configuration

1. Create a `.env` file in the project root (optional for OpenAI):

```bash
OPENAI_API_KEY=your_api_key_here
```

- If `OPENAI_API_KEY` is set, the app will use GPT-4o for vision tasks
- If not set, it will use local Ollama models (gemma3:12b and llava:latest)

2. If using Ollama, ensure you have the required models:

```bash
ollama pull gemma3:12b
ollama pull llava:latest
```

## Running the Application

Start the Flask web application:

```bash
python app.py
```

The app will be available at: `http://localhost:5555`

## Usage

1. **Upload a PDF**: Navigate to the home page and upload a PDF document
2. **Document Processing**: The app will extract text, images, and structure from the PDF
3. **View Document**: Browse the processed document with its hierarchical structure
4. **Query**: Ask questions about the document with AI-powered Q&A
5. **Image Analysis**: Click on images to get detailed descriptions

## Project Structure

- `app.py` - Main Flask application (app.py:1)
- `document_parser.py` - PDF parsing and structure extraction (document_parser.py:1)
- `query_agent.py` - AI query agent for Q&A
- `utils.py` - Utility functions
- `templates/` - HTML templates
- `static/` - Static assets
- `../uploads/` - Uploaded PDF files
- `../v2/output/` - Processed document data and images
