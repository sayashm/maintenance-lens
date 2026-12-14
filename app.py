import re
from html import escape
from functools import lru_cache

import gradio as gr

from maintenance_lens.engine import QAEngine


@lru_cache(maxsize=1)
def get_engine(file_path: str) -> QAEngine:
    """Reuse the engine for the current PDF."""
    return QAEngine(file_path)


def format_evidence(source: str, answer: str) -> str:
    """Extract the supporting sentence and highlight the answer."""

    start = source.find(answer)

    if not answer or start == -1:
        return escape(source)

    end = start + len(answer)

    boundaries = list(
        re.finditer(r"(?<=[.!?])\s+", source)
    )

    left = max(
        (m.end() for m in boundaries if m.end() <= start),
        default=0,
    )

    right = min(
        (m.start() for m in boundaries if m.start() >= end),
        default=len(source),
    )

    before = escape(source[left:start])
    after = escape(source[end:right])
    highlighted = escape(answer)

    return (
        '<p style="font-size:16px; line-height:1.8;">'
        f'{before}'
        '<mark style="background:#fde68a; color:#422006; '
        'padding:2px 4px; border-radius:4px;">'
        f'{highlighted}</mark>'
        f'{after}</p>'
    )


def ask_document(file_path: str, question: str):
    """Answer a question and return supporting evidence."""

    if not file_path:
        return "Please upload a PDF.", "", "", ""

    if not question or not question.strip():
        return "Please enter a question.", "", "", ""

    try:
        engine = get_engine(file_path)
        result = engine.ask(question)

        if not result["has_answer"]:
            return "No reliable answer found.", "", "", ""

        return (
            result["answer"],
            str(result["page_number"]),
            format_evidence(
                result["source"],
                result["answer"],
            ),
            result["source"],
        )

    except Exception:
        return "Unable to process the document or question.", "", "", ""


with gr.Blocks() as demo:

    gr.Markdown("# MaintenanceLens")

    gr.Markdown(
        "Evidence-based question answering "
        "for industrial documents."
    )

    pdf = gr.File(
        label="Upload PDF",
        file_types=[".pdf"],
        type="filepath",
    )

    question = gr.Textbox(
        label="Your question",
        placeholder="Ask a question about the document...",
    )

    submit = gr.Button(
        "Find answer",
        variant="primary",
    )

    gr.Markdown("## Results")

    with gr.Row():
        answer = gr.Textbox(
            label="Answer",
            interactive=False,
            scale=4,
        )

        page = gr.Textbox(
            label="Source page",
            interactive=False,
            scale=1,
        )

    gr.Markdown("### Supporting evidence")

    evidence = gr.HTML()

    with gr.Accordion(
        "View full source passage",
        open=False,
    ):
        source = gr.Textbox(
            label="Original passage",
            lines=8,
            interactive=False,
        )

    submit.click(
        fn=ask_document,
        inputs=[pdf, question],
        outputs=[answer, page, evidence, source],
    )

    question.submit(
        fn=ask_document,
        inputs=[pdf, question],
        outputs=[answer, page, evidence, source],
    )


if __name__ == "__main__":
    demo.launch(share=False)