
import os
import sys
import json
import re
import time
from datetime import datetime

from langgraph.types import Send
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_community.tools.tavily_search import TavilySearchResults

from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# Project path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from research_and_analyst.backend_server.models import (
    Analyst,
    Perspectives,
    GenerateAnalystsState,
    InterviewState,
    ResearchGraphState,
    SearchQuery,
)
from research_and_analyst.utils.model_loader import ModelLoader
from research_and_analyst.prompt_lib.prompt_locator import *


# ============================================================
# CONFIGURATION
# ============================================================

MAX_RETRIES = 5
MAX_SEARCH_RESULTS = 3
MAX_SEARCH_CONTENT_CHARS = 1500
MAX_CONTEXT_CHARS = 9000


# ============================================================
# HELPERS
# ============================================================

def invoke_with_retry(runnable, messages, max_retries=MAX_RETRIES):
    """Retry temporary rate-limit errors using exponential backoff."""

    for attempt in range(max_retries + 1):
        try:
            return runnable.invoke(messages)
        except Exception as exc:
            error_text = str(exc).lower()

            is_rate_limit = any(
                token in error_text
                for token in (
                    "429",
                    "rate_limit",
                    "rate limit",
                    "too many requests",
                    "tokens per minute",
                    "tpm",
                )
            )

            if not is_rate_limit or attempt >= max_retries:
                raise

            delay = min(15 * (2 ** attempt), 90)
            print(
                f"Rate limit reached. Retrying in {delay} seconds "
                f"({attempt + 1}/{max_retries})."
            )
            time.sleep(delay)

    raise RuntimeError("LLM request failed after retries.")


def get_content(response):
    """Return text from a LangChain message or plain value."""

    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        output = []
        for item in content:
            if isinstance(item, dict):
                output.append(str(item.get("text", item)))
            else:
                output.append(str(item))
        return "\n".join(output).strip()

    return str(content).strip()


def parse_json_response(response):
    """Parse a JSON object from the model response."""

    raw = get_content(response)

    raw = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")

    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start:end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON returned by model:\n{raw}"
            ) from exc

    raise ValueError(f"Model did not return a JSON object:\n{raw}")


def compact_text(value, max_chars=MAX_CONTEXT_CHARS):
    """Limit prompt context size."""

    text = "" if value is None else str(value)

    if len(text) <= max_chars:
        return text

    return text[:max_chars] + "\n[Content truncated.]"


def replace_prompt_variables(prompt, replacements):
    """
    Replace known placeholders without str.format().
    This avoids KeyError when prompt examples contain JSON braces.
    """

    for key, value in replacements.items():
        prompt = prompt.replace("{" + key + "}", str(value))

    return prompt


def normalize_analysts(parsed):
    """
    Normalize model-generated analyst dictionaries, including role,
    before validating against the existing Perspectives schema.
    """

    analysts_data = parsed.get("analysts")

    if not isinstance(analysts_data, list):
        raise ValueError(
            "Model response must contain an 'analysts' list."
        )

    normalized = []

    for index, item in enumerate(analysts_data, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"Analyst {index} must be a JSON object."
            )

        description = item.get("description") or (
            item.get("persona")
            or "Research analyst focused on the requested topic."
        )

        persona = item.get("persona") or description

        analyst = {
            "id": item.get("id") or f"analyst_{index}",
            "name": item.get("name") or f"Research Analyst {index}",
            "role": item.get("role") or "Research Analyst",
            "affiliation": (
                item.get("affiliation") or "Independent Research"
            ),
            "description": description,
            "persona": persona,
        }

        normalized.append(analyst)

    parsed["analysts"] = normalized

    if hasattr(Perspectives, "model_validate"):
        validated = Perspectives.model_validate(parsed)
    else:
        validated = Perspectives.parse_obj(parsed)

    return validated.analysts


# ============================================================
# INTERVIEW SUBGRAPH
# ============================================================

def build_interview_graph(llm, tavily_search):
    """Create the graph that interviews an analyst and writes a section."""

    memory = MemorySaver()

    def generation_question(state: InterviewState):
        analyst = state["analyst"]
        messages = state.get("messages", [])

        prompt = ANALYST_ASK_QUESTIONS.format(
            goals=analyst.persona
        )

        response = invoke_with_retry(
            llm,
            [SystemMessage(content=prompt), *messages],
        )

        return {"messages": [response]}

    def search_web(state: InterviewState):
        messages = state.get("messages", [])

        prompt = (
            str(GENERATE_SEARCH_QUERY)
            + '\nReturn valid JSON with a non-empty string field '
              'named "search_query". Return JSON only.'
        )

        response = invoke_with_retry(
            llm,
            [SystemMessage(content=prompt), *messages],
        )

        parsed = parse_json_response(response)
        query = parsed.get("search_query")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "The model did not return a valid search_query."
            )

        print(f"\nWeb search: {query}")

        results = tavily_search.invoke({"query": query.strip()})

        if isinstance(results, dict):
            results = results.get("results", [])

        formatted = []

        for result in (results or [])[:MAX_SEARCH_RESULTS]:
            url = result.get("url", "URL unavailable")
            content = compact_text(
                result.get("content", ""),
                MAX_SEARCH_CONTENT_CHARS,
            )

            formatted.append(
                f"Source URL: {url}\n{content}"
            )

        context = "\n\n---\n\n".join(formatted)

        if not context:
            context = (
                "No useful search results were returned. "
                "Do not invent facts or source URLs."
            )

        return {"context": [context]}

    def generate_answer(state: InterviewState):
        analyst = state["analyst"]
        messages = state.get("messages", [])
        context = "\n\n".join(state.get("context", []))

        prompt = GENERATE_ANSWERS.format(
            goals=analyst.persona,
            context=compact_text(context),
        )

        response = invoke_with_retry(
            llm,
            [SystemMessage(content=prompt), *messages],
        )

        response.name = "expert"
        return {"messages": [response]}

    def save_interview(state: InterviewState):
        transcript = get_buffer_string(state.get("messages", []))
        return {"interview": transcript}

    def write_section(state: InterviewState):
        analyst = state["analyst"]
        context = "\n\n".join(state.get("context", []))
        interview = state.get("interview", "")

        prompt = WRITE_SECTION.format(
            focus=analyst.description
        )

        user_content = (
            f"Analyst role: {analyst.role}\n"
            f"Research focus: {analyst.description}\n\n"
            f"Interview:\n{compact_text(interview, 2500)}\n\n"
            f"Retrieved sources:\n{compact_text(context)}\n\n"
            "Write a factual research section. Preserve source URLs. "
            "Do not invent citations, facts, or statistics."
        )

        response = invoke_with_retry(
            llm,
            [
                SystemMessage(content=prompt),
                HumanMessage(content=user_content),
            ],
        )

        return {
            "sections": [
                compact_text(get_content(response), 5000)
            ]
        }

    builder = StateGraph(InterviewState)

    builder.add_node("ask_question", generation_question)
    builder.add_node("search_web", search_web)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("save_interview", save_interview)
    builder.add_node("write_section", write_section)

    builder.add_edge(START, "ask_question")
    builder.add_edge("ask_question", "search_web")
    builder.add_edge("search_web", "generate_answer")
    builder.add_edge("generate_answer", "save_interview")
    builder.add_edge("save_interview", "write_section")
    builder.add_edge("write_section", END)

    return builder.compile(checkpointer=memory)


# ============================================================
# REPORT GENERATOR
# ============================================================

class AutonomousReportGenerator:

    def __init__(self, llm):
        self.llm = llm
        self.memory = MemorySaver()
        self.tavily_search = TavilySearchResults(
            max_results=MAX_SEARCH_RESULTS
        )

    # --------------------------------------------------------
    # CREATE ANALYSTS
    # --------------------------------------------------------

    def create_analyst(self, state: GenerateAnalystsState):
        topic = state.get("topic", "").strip()
        max_analysts = int(state.get("max_analysts", 1))
        feedback = state.get("human_analyst_feedback", "")

        if not topic:
            raise ValueError("Research topic cannot be empty.")

        prompt = replace_prompt_variables(
            str(CREATE_ANALYSTS_PROMPT),
            {
                "topic": topic,
                "max_analysts": max_analysts,
                "human_analyst_feedback": (
                    feedback or "No additional feedback."
                ),
            },
        )

        prompt += """

OUTPUT REQUIREMENTS:
Return a valid JSON object only.
The top-level object must contain an "analysts" array.

Every analyst MUST include all six fields:
- "id": unique string identifier
- "name": analyst name
- "role": professional research role
- "affiliation": organization or independent affiliation
- "description": short description of research focus
- "persona": detailed research perspective and expertise

Example structure:
{
  "analysts": [
    {
      "id": "analyst_1",
      "name": "NLP Research Analyst",
      "role": "Natural Language Processing Research Analyst",
      "affiliation": "Independent Research",
      "description": "Studies NLP methods and their applications.",
      "persona": "Examines NLP concepts, machine learning methods, "
                 "real-world applications, and current limitations."
    }
  ]
}

Generate exactly the requested number of analysts.
Do not omit any field. Do not use Markdown fences.
"""

        response = invoke_with_retry(
            self.llm,
            [
                SystemMessage(content=prompt),
                HumanMessage(
                    content=(
                        f"Generate {max_analysts} analyst(s) for "
                        f"the research topic: {topic}. "
                        "Return valid JSON only."
                    )
                ),
            ],
        )

        parsed = parse_json_response(response)
        analysts = normalize_analysts(parsed)

        if not analysts:
            raise ValueError("No analysts were generated.")

        print("\nGenerated analysts:")

        for index, analyst in enumerate(analysts, start=1):
            print(f"\n{index}. {analyst.name}")
            print(f"Role: {analyst.role}")
            print(f"Affiliation: {analyst.affiliation}")
            print(f"Description: {analyst.description}")

        return {"analysts": analysts}

    # --------------------------------------------------------
    # HUMAN FEEDBACK
    # --------------------------------------------------------

    def human_feedback(self, state: ResearchGraphState):
        return {}

    # --------------------------------------------------------
    # COMPILE REPORT BODY
    # --------------------------------------------------------

    def write_report(self, state: ResearchGraphState):
        topic = state.get("topic", "")
        sections = state.get("sections", [])

        if not sections:
            raise ValueError(
                "No research sections were generated."
            )

        context = compact_text(
            "\n\n".join(str(section) for section in sections)
        )

        response = invoke_with_retry(
            self.llm,
            [
                SystemMessage(
                    content=(
                        f"Compile a factual research report about '{topic}'. "
                        "Organize the findings with clear headings. "
                        "Preserve source URLs. Do not invent facts. "
                        "Write the main body only, not the introduction "
                        "or conclusion."
                    )
                ),
                HumanMessage(
                    content=f"Research findings:\n\n{context}"
                ),
            ],
        )

        return {"content": get_content(response)}

    # --------------------------------------------------------
    # INTRODUCTION
    # --------------------------------------------------------

    def write_introduction(self, state: ResearchGraphState):
        topic = state.get("topic", "")
        content = compact_text(state.get("content", ""))

        response = invoke_with_retry(
            self.llm,
            [
                SystemMessage(
                    content=(
                        f"Write a concise introduction for a research "
                        f"report about '{topic}'. Explain the topic, "
                        "scope, and importance. Do not invent facts. "
                        "Return only the introduction."
                    )
                ),
                HumanMessage(content=content),
            ],
        )

        return {"introduction": get_content(response)}

    # --------------------------------------------------------
    # CONCLUSION
    # --------------------------------------------------------

    def write_conclusion(self, state: ResearchGraphState):
        topic = state.get("topic", "")
        content = compact_text(state.get("content", ""))

        response = invoke_with_retry(
            self.llm,
            [
                SystemMessage(
                    content=(
                        f"Write a concise conclusion for a research "
                        f"report about '{topic}'. Summarize key findings "
                        "and limitations without introducing unsupported "
                        "facts. Return only the conclusion."
                    )
                ),
                HumanMessage(content=content),
            ],
        )

        return {"conclusion": get_content(response)}

    # --------------------------------------------------------
    # FINALIZE REPORT
    # --------------------------------------------------------

    def finalize_report(self, state: ResearchGraphState):
        topic = state.get("topic", "Research Topic")
        introduction = state.get("introduction", "")
        body = state.get("content", "")
        conclusion = state.get("conclusion", "")

        final_report = (
            f"# Research Report: {topic}\n\n"
            f"## Introduction\n\n{introduction}\n\n"
            f"## Research Findings\n\n{body}\n\n"
            f"## Conclusion\n\n{conclusion}"
        )

        return {"final_report": final_report}

    # ========================================================
    # SAVE DOCX OR PDF
    # ========================================================

    def save_report(
        self,
        final_report,
        topic,
        format="docx",
        save_dir=None,
    ):
        safe_topic = re.sub(r'[\\/*?:"<>|]', "_", topic)
        safe_topic = re.sub(r"\s+", "_", safe_topic).strip("_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        format = format.lower()

        if format not in ("docx", "pdf"):
            raise ValueError("Format must be 'docx' or 'pdf'.")

        if save_dir is None:
            save_dir = os.path.join(
                PROJECT_ROOT,
                "generated_report",
            )

        os.makedirs(save_dir, exist_ok=True)

        file_path = os.path.join(
            save_dir,
            f"{safe_topic}_{timestamp}.{format}",
        )

        if format == "docx":
            self._save_as_docx(final_report, file_path)
        else:
            self._save_as_pdf(final_report, file_path)

        print(f"Report saved: {file_path}")
        return file_path

    def _save_as_docx(self, text, file_path):
        document = Document()

        for line in text.splitlines():
            if line.startswith("# "):
                document.add_heading(line[2:], level=1)
            elif line.startswith("## "):
                document.add_heading(line[3:], level=2)
            elif line.startswith("### "):
                document.add_heading(line[4:], level=3)
            elif line.strip():
                document.add_paragraph(line)
            else:
                document.add_paragraph("")

        document.save(file_path)

    def _save_as_pdf(self, text, file_path):
        pdf = canvas.Canvas(file_path, pagesize=letter)

        page_width, page_height = letter
        left_margin = 50
        right_margin = 50
        top_margin = 50
        bottom_margin = 50

        max_width = page_width - left_margin - right_margin
        y = page_height - top_margin

        for original_line in text.splitlines():
            line = original_line.strip()

            if not line:
                y -= 10
                if y < bottom_margin:
                    pdf.showPage()
                    y = page_height - top_margin
                continue

            if line.startswith("# "):
                font, size, line = "Helvetica-Bold", 16, line[2:]
            elif line.startswith("## "):
                font, size, line = "Helvetica-Bold", 13, line[3:]
            elif line.startswith("### "):
                font, size, line = "Helvetica-Bold", 11, line[4:]
            else:
                font, size = "Helvetica", 9

            pdf.setFont(font, size)

            chars_per_line = max(
                30,
                int(max_width / (size * 0.52)),
            )

            wrapped = [
                line[i:i + chars_per_line]
                for i in range(0, len(line), chars_per_line)
            ] or [""]

            for wrapped_line in wrapped:
                if y < bottom_margin:
                    pdf.showPage()
                    y = page_height - top_margin
                    pdf.setFont(font, size)

                pdf.drawString(left_margin, y, wrapped_line)
                y -= size + 5

        pdf.save()

    # ========================================================
    # BUILD LANGGRAPH
    # ========================================================

    def build_graph(self):
        builder = StateGraph(ResearchGraphState)

        interview_graph = build_interview_graph(
            self.llm,
            self.tavily_search,
        )

        def initiate_all_interviews(state: ResearchGraphState):
            topic = state.get("topic", "")
            analysts = state.get("analysts", [])

            if not analysts:
                raise ValueError(
                    "No analysts available for interviews."
                )

            return [
                Send(
                    "conduct_interview",
                    {
                        "analyst": analyst,
                        "messages": [
                            HumanMessage(
                                content=(
                                    f"Let's research the topic: {topic}. "
                                    "Please begin with a useful question."
                                )
                            )
                        ],
                        "max_num_turns": 2,
                        "context": [],
                        "interview": "",
                        "sections": [],
                    },
                )
                for analyst in analysts
            ]

        builder.add_node("create_analyst", self.create_analyst)
        builder.add_node("human_feedback", self.human_feedback)
        builder.add_node("conduct_interview", interview_graph)
        builder.add_node("write_report", self.write_report)
        builder.add_node("write_introduction", self.write_introduction)
        builder.add_node("write_conclusion", self.write_conclusion)
        builder.add_node("finalize_report", self.finalize_report)

        builder.add_edge(START, "create_analyst")
        builder.add_edge("create_analyst", "human_feedback")

        builder.add_conditional_edges(
            "human_feedback",
            initiate_all_interviews,
            ["conduct_interview"],
        )

        builder.add_edge("conduct_interview", "write_report")
        builder.add_edge("write_report", "write_introduction")
        builder.add_edge("write_introduction", "write_conclusion")
        builder.add_edge("write_conclusion", "finalize_report")
        builder.add_edge("finalize_report", END)

        return builder.compile(
            interrupt_before=["human_feedback"],
            checkpointer=self.memory,
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\n=== Autonomous Research Report Generator ===\n")

    topic = input("Enter your research topic: ").strip()

    if not topic:
        raise SystemExit("Research topic cannot be empty.")

    try:
        raw_count = input(
            "Number of analysts (1 recommended; default 1): "
        ).strip()

        max_analysts = int(raw_count or "1")

        if max_analysts < 1:
            raise ValueError

    except ValueError:
        raise SystemExit(
            "Enter a valid positive integer for the number of analysts."
        )

    llm = ModelLoader().load_llm()
    reporter = AutonomousReportGenerator(llm)
    graph = reporter.build_graph()

    thread = {
        "configurable": {
            "thread_id": (
                "research-"
                + datetime.now().strftime("%Y%m%d%H%M%S")
            )
        }
    }

    initial_state = {
        "topic": topic,
        "max_analysts": max_analysts,
        "human_analyst_feedback": "",
    }

    print("\nGenerating analyst personas...\n")

    for _ in graph.stream(
        initial_state,
        thread,
        stream_mode="values",
    ):
        pass

    checkpoint = graph.get_state(thread)
    analysts = checkpoint.values.get("analysts", [])

    if not analysts:
        raise SystemExit(
            "No analysts were generated. Check the model response "
            "and the fields in models.py."
        )

    print("\n--- Analyst Review ---")

    for index, analyst in enumerate(analysts, start=1):
        print(f"\n{index}. {analyst.name}")
        print(f"Role: {analyst.role}")
        print(f"Affiliation: {analyst.affiliation}")
        print(f"Description: {analyst.description}")

    feedback = input(
        "\nEnter feedback, or press Enter to continue: "
    ).strip()

    if feedback:
        graph.update_state(
            thread,
            {"human_analyst_feedback": feedback},
            as_node="human_feedback",
        )

    print("\nStarting research and report generation...\n")

    for _ in graph.stream(
        None,
        thread,
        stream_mode="values",
    ):
        pass

    final_state = graph.get_state(thread)
    final_report = final_state.values.get("final_report")

    if not final_report:
        raise SystemExit(
            "No final report was generated. Inspect the traceback "
            "to identify the graph node that failed."
        )

    print("\nReport generation completed.")

    docx_path = reporter.save_report(
        final_report,
        topic,
        format="docx",
    )

    pdf_path = reporter.save_report(
        final_report,
        topic,
        format="pdf",
    )

    print("\nGenerated files:")
    print(f"DOCX: {docx_path}")
    print(f"PDF:  {pdf_path}")
