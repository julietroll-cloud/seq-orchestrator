# app.py
import os, json, re, textwrap
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI(title="Sequence Orchestrator API")

def read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

# ----------- PROMPTS ----------------
SYS_OVERVIEW  = read("prompts/overview.system.txt")
SYS_CONTENT   = read("prompts/content_overview.system.txt")
SYS_IMPL      = read("prompts/implementation.system.txt")
SYS_TASK_CONTENT_MS = read("prompts/task_content_overview.system.txt")          # middle school
SYS_TASK_CONTENT_AP = read("prompts/task_content_overview_ap.system.txt")       # AP

# one prompt per task type
TASK_PROMPTS = {
  "reading_video":      "prompts/tasks/reading_video.system.txt",
  "lecture":            "prompts/tasks/lecture.system.txt",
  "modeling":           "prompts/tasks/modeling.system.txt",
  "investigation":      "prompts/tasks/investigation.system.txt",
  "data_analysis":      "prompts/tasks/data_analysis.system.txt",
  "argumentation":      "prompts/tasks/argumentation.system.txt",
  "research":           "prompts/tasks/research.system.txt",
  "problem_set":        "prompts/tasks/problem_set.system.txt",
}

# ----------- INPUT MODEL ------------
class Brief(BaseModel):
    title: str
    grade_band: str = Field(pattern="^(K-2|3-5|6-8|9-10|11-12)$")
    duration_days: int
    standards: list[str]
    details: dict = {}   # may include task_plan, phenomenon, resources, AP flags, etc.

# ----------- LLM HELPERS ------------
def llm(system_prompt: str, user_payload: dict, model="gpt-5.1", max_tokens=4000, temp=0.2) -> str:
    r = client.responses.create(
        model=model,
        reasoning={"effort":"medium"},
        input=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":json.dumps(user_payload)}
        ],
        temperature=temp,
        max_output_tokens=max_tokens,
    )
    return r.output_text.strip()

def enforce_xml_fences(text: str) -> str:
    # Wrap bare <math>…</math> blocks in ```xml fences
    return re.sub(r'(?is)(<math[^>]*>.*?</math>)', r'```xml\n\1\n```', text)

def validate_task_text(s: str):
    must = ["Directions", "Task Content Overview", "Implementation"]
    for m in must:
        if f"\n## {m}" not in s and f"\n### {m}" not in s and f"\n{m}:" not in s:
            raise ValueError(f"Missing section: {m}")
    if "<math" in s and "```xml" not in s:
        raise ValueError("MathML found without xml fences")

def is_ap_mode(brief: dict) -> bool:
    d = brief.get("details", {}) or {}
    if d.get("ap", False): return True
    if d.get("ap_unit"): return True
    if d.get("ap_content_details"): return True
    if brief.get("grade_band") in ("9-10","11-12") and d.get("ap_like", False):
        return True
    return False

# ----------- PIPELINE STEPS ---------
def run_overview(brief: dict) -> str:
    txt = llm(SYS_OVERVIEW, {"brief": brief, "prior_outputs": {}}, max_tokens=2500)
    return enforce_xml_fences(txt)

def run_content_overview(brief: dict, overview: str) -> str:
    txt = llm(SYS_CONTENT, {"brief": brief, "prior_outputs": {"overview": overview}}, max_tokens=3500)
    return enforce_xml_fences(txt)

def run_task_unit(task: dict, brief: dict, prior_outputs: dict) -> str:
    # 1) main task body (Directions, parts, etc.)
    sys_task = read(TASK_PROMPTS[task["type"]])
    body = llm(sys_task, {"brief": brief, "task": task, "prior_outputs": prior_outputs}, max_tokens=2500)
    body = enforce_xml_fences(body)

    # 2) task content overview (MS vs AP)
    details = (brief.get("details") or {})
    ms_inputs = {
        "content_resources": details.get("content_resources"),
        "resource_page_range": details.get("resource_page_range"),  # {"source":"Textbook","start_page":X,"end_page":Y}
    }
    ap_inputs = {
        "resources": {
            "CED": details.get("ced"),
            "proposal": details.get("proposal"),
            "textbook": details.get("textbook"),
        },
        "textbook_page_range": details.get("textbook_page_range"),  # {"start_page":X,"end_page":Y}
        "ap_unit": details.get("ap_unit"),
        "content_details": details.get("ap_content_details"),       # ["5.1","5.2"]
        "calculus_required": bool(details.get("calculus_required", False)),
    }

    if is_ap_mode(brief):
        tco_payload = {"brief": brief, "task": task, "task_body": body, "prior_outputs": prior_outputs, **ap_inputs}
        tco = llm(SYS_TASK_CONTENT_AP, tco_payload, max_tokens=1400)
    else:
        tco_payload = {"brief": brief, "task": task, "task_body": body, "prior_outputs": prior_outputs, **ms_inputs}
        tco = llm(SYS_TASK_CONTENT_MS, tco_payload, max_tokens=1400)
    tco = enforce_xml_fences(tco)

    # 3) implementation (uses TCO)
    impl = llm(
        SYS_IMPL,
        {"brief": brief, "task": task, "task_body": body, "task_content_overview": tco, "prior_outputs": prior_outputs},
        max_tokens=1200
    )
    impl = enforce_xml_fences(impl)

    merged = body.strip() + "\n\n" + "## Task Content Overview\n" + tco.strip() + "\n\n" + impl.strip()
    validate_task_text(merged)
    return merged

def build_tasks_section(brief: dict, plan: list, prior_outputs: dict) -> str:
    parts = []
    for t in plan:
        parts.append(run_task_unit(t, brief, prior_outputs))
    return "\n\n".join(parts)

def assemble(overview: str, content_overview: str, tasks_md: str, assessment_md: str) -> str:
    return textwrap.dedent(f"""\
    # Sequence Overview
    {overview.strip()}

    # Sequence Content Overview
    {content_overview.strip()}

    # Tasks
    {tasks_md.strip()}

    # Assessment
    {assessment_md.strip()}
    """).strip()

# ----------- API ENDPOINT -----------
@app.post("/api/run-pipeline")
def run_pipeline(brief: Brief):
    b = brief.model_dump()

    overview = run_overview(b)
    content_overview = run_content_overview(b, overview)

    plan = b.get("details", {}).get("task_plan", [])
    tasks_md = build_tasks_section(b, plan, {"overview": overview, "content_overview": content_overview})

    # Replace with your assessment worker if you have one wired
    assessment_md = "*(Assessment generated by your assessment prompt goes here; wire as needed.)*"

    out = assemble(overview, content_overview, tasks_md, assessment_md)

    # global sanity check
    for must in ["# Sequence Overview", "# Sequence Content Overview", "# Tasks", "# Assessment"]:
        if must not in out:
            raise ValueError(f"Missing section: {must}")

    return {"sequence_markdown": out}
