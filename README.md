# Healthcare RAG Assistant

We will build this project step by step to demonstrate:

- Python
- LLMs
- Prompt engineering
- RAG
- Embeddings
- Vector databases
- Tool calling
- Healthcare-focused document retrieval
- API development
- Evaluation and hallucination reduction

## Current stage

The starter project currently contains a simple OpenAI API call.

## Setup on Windows

1. Open Command Prompt in this folder.
2. Create a virtual environment:

   python -m venv venv

3. Activate it:

   venv\Scripts\activate

4. Install dependencies:

   pip install -r requirements.txt

5. Copy `.env.example` to `.env`.
6. Put your OpenAI API key in `.env`:

   OPENAI_API_KEY=your_api_key_here

7. Run:

   python main.py

Never upload `.env` or your API key to GitHub.
