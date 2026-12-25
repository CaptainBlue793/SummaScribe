<div align="center">

<img src="Images/logo.svg" width="96" alt="SummaScribe logo">

# SummaScribe

**Turn a long document into a short summary, and see which page each sentence came from.**

<a href="#install"><b>Get Started</b></a>

<sub>Free, no API key · Works without a model download · Optional AI on your own computer · <a href="docs/guide.md">Guide</a></sub>

</div>

<p align="center">
  <img src="Images/screenshot.png" width="880" alt="SummaScribe with its sample document: a four-sentence summary, and counts showing 109 words reduced to 49">
</p>

## What's Inside

SummaScribe reads PDFs, text files and pasted notes. It has two ways to summarise them:

| | Extractive (Default) | Local AI (Optional) |
|---|---|---|
| **What it does** | Picks the most important sentences, word for word | Rewrites the text in new words |
| **Page references** | Yes, for every sentence | No |
| **Can it get facts wrong?** | It only quotes, but can leave things out | Yes, so check it against the original |
| **What it needs** | Nothing extra | A one-time model download |

- **Reads the whole document.** Long text is handled in sections, never silently cut off.
- **Lets you choose pages.** Summarise a page range, and check it against the original text.
- **Opens locked PDFs** if you enter the password.
- **Exports the summary** as Markdown or JSON, with its sources.

## Install

You need Python 3.12. Then run:

```bash
git clone https://github.com/CaptainBlue793/SummaScribe.git
cd SummaScribe
python -m pip install -r requirements.txt
python -m streamlit run Summascribe.py  # opens SummaScribe at http://localhost:8501
```

### Add Local AI

This step is optional. It installs PyTorch and downloads the
[LaMini-Flan-T5](https://huggingface.co/MBZUAI/LaMini-Flan-T5-248M) model once:

```bash
python -m pip install -r requirements-ai.txt
python download_model.py
```

Then choose **Local AI** in the sidebar. It uses an NVIDIA graphics card if PyTorch can find one, and
the processor otherwise. To use a different model, see [the guide](docs/guide.md#enable-local-ai).

## Your First Summary

1. Click **Try a sample document**, or upload your own.
2. Choose the number of sentences in the sidebar.
3. Click **Create summary**. **Evidence & sections** shows the page each sentence came from.

## How It Works

<p align="center">
  <img src="Images/diagrams/01-overview.svg" alt="How SummaScribe works: it reads the text of your document and keeps the page numbers; the extractive method scores sentences with TF-IDF and picks the best without repeats; the local AI method cuts the text into pieces of up to 512 tokens, which LaMini-Flan-T5 rewrites and combines; the digest can be downloaded as Markdown or JSON">
</p>

<p align="center"><sub>🟦 your document · 🟨 your choice · 🟩 processing · 🟪 uses an AI model · 🟥 interface · 🟧 files you download</sub></p>

1. **Read.** SummaScribe takes the text out of your document and remembers the page numbers.
2. **Summarise.** The extractive method scores each sentence by how well it represents the whole
   document, and avoids picking two that say the same thing. Local AI summarises each section, then
   summarises those summaries.
3. **Check.** The summary, its sources and the original text each have their own tab.

### Built With

Python, scikit-learn, pypdf and Streamlit, plus PyTorch and Transformers for Local AI, with 14 tests.
[The guide](docs/guide.md) covers the settings, the limits and how to run the tests.

## Privacy

- Documents are processed in memory by the computer running the app, and are not saved to disk.
- Local AI runs on that same computer. Nothing is downloaded or sent out while you summarise.
- Exported files contain text from your document.

## Good To Know

- Scanned PDFs don't work, because SummaScribe can't read text inside images.
- Files can be up to 20 MB, 500 pages and 300,000 characters.
- The LaMini model has a non-commercial licence (CC BY-NC 4.0).
