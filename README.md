# IBM Generative AI Engineering Capstone

This folder contains the notebook and local Gradio application for the
Module 16 Unit 6 capstone project.

## Run the Notebook

```bash
cd /Users/maanyatandon/Documents/IBM-GenAI-Course/capstone_project
source .venv/bin/activate
jupyter lab
```

Open `capstone_tasks.ipynb` and select the `IBM GenAI Capstone` kernel.
Tasks 1 through 5 have one screenshot-ready code cell each.

## Run the QA Bot

```bash
cd /Users/maanyatandon/Documents/IBM-GenAI-Course/capstone_project
source .venv/bin/activate
python qa_bot.py
```

Open the local Gradio URL, upload `data/lora-review-paper.pdf`, and ask:

```text
What this paper is talking about?
```

The paper PDF used in the assignment is available from IBM here:

https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/WgM1DaUn2SYPcCg_It57tA/A-Comprehensive-Review-of-Low-Rank-Adaptation-in-Large-Language-Models-for-Efficient-Parameter-Tuning-1.pdf

## Assignment Note

The provided `new-Policies.txt` file does not contain a smoking-policy
section. Task 4 still uses the required `Smoking policy` query and returns
the five nearest available policy chunks from the provided document.
