# Synthetic Data Generator

A local and cloud-deployable tool that generates batches of realistic synthetic files using LLMs — with intelligent, content-derived filenames and configurable output formats.

Built with Groq's inference API and Gradio.

---

## What It Does

Give it a schema description, pick a file format, and it generates as many synthetic files as you need — packaged into a downloadable ZIP.

Unlike simple data generators, this tool:
- Derives **filenames from the record content itself** (e.g. a record with `"name": "Sarah Johnson"` becomes `sarah_johnson.json`) rather than generic numbered files
- Calls the LLM in **configurable batches** to handle large generation jobs efficiently
- Enforces **filename uniqueness** locally, so no two files ever collide
- Supports multiple output formats: `json`, `jsonl`, `csv`, `txt`, `md`

---

## Demo

> Hosted on Hugging Face Spaces — [link here]

---

## Use Cases

- Generating training data for ML models
- Populating dev/test databases with realistic fake records
- Creating synthetic documents (contracts, reports, employee records) for testing pipelines
- Rapidly prototyping data schemas before building real data infrastructure

---

## Stack

| Component | Tool |
|---|---|
| LLM Inference | [Groq API](https://groq.com) |
| Model | `openai/gpt-oss-20b` |
| UI | [Gradio](https://gradio.app) |
| Package Manager | [uv](https://github.com/astral-sh/uv) |

---

## Local Setup

**Prerequisites:** Python 3.11+, [uv](https://github.com/astral-sh/uv#installation)

```bash
git clone https://github.com/YOUR_USERNAME/dynamic-synthetic-data-generator
cd dynamic-synthetic-data-generator

uv add gradio openai python-dotenv
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

Run:

```bash
uv run app.py
```

Then open the local Gradio URL printed in your terminal.

---

## Usage

1. **Describe your schema** — paste a sample record or describe the fields you want
2. **Choose a file format** — json, jsonl, csv, txt, or md
3. **Set how many files** — up to 200
4. **Set batch size** — how many files per LLM call (10 is a good default)
5. Hit **Generate** and download the ZIP

**Example schema input:**
```
Generate synthetic employee records with fields:
- full_name (realistic)
- employee_id (format: E-XXX)
- role
- department
- salary_usd
- hire_date
```

**Example output:** a ZIP containing files like `sarah_johnson.json`, `marcus_rivera.json`, `priya_nair.json` — each with unique, realistic data.

---

## Project Structure

```
app.py               # Main application
requirements.txt     # HF Spaces deployment
pyproject.toml       # uv project config
.env                 # API keys (never commit this)
.gitignore
README.md
```

---

## Deploying to Hugging Face Spaces

1. Create a new Space (SDK: Gradio)
2. Add `GROQ_API_KEY` under Space Settings → Secrets
3. Push `app.py` and `requirements.txt`

---

## Author

**Nawal** — AI/LLM Engineer  
[GitHub](https://github.com/nawal-syeda) · [LinkedIn](https://www.linkedin.com/in/nawal-fatima-709703198/) · [Hugging Face](https://huggingface.co/spaces/nawal-syeda/Synthetic-data-generator)