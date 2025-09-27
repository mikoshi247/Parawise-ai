from transformers import pipeline
import gradio as gr

# Load base models
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
qa_model = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

# Functions
def summarize_text(text, style):
    summary = summarizer(text, max_length=130, min_length=30, do_sample=False)[0]['summary_text']
    if style == "Formal":
        return f"In summary: {summary}"
    elif style == "Casual":
        return f"Here's the gist: {summary}"
    elif style == "Bullet Points":
        return "• " + " ".join(summary.split(". "))
    return summary

def rewrite_text(text, tone):
    if tone == "Professional":
        return f"As per my understanding: {text}"
    elif tone == "Friendly":
        return f"Hey! So basically: {text}"
    else:
        return text

def answer_question(context, question):
    answer = qa_model(question=question, context=context)
    return answer["answer"]

# Gradio Tabs
with gr.Blocks() as demo:
    gr.Markdown("# 🧠 Immersive AI Assistant\nChoose a task below and interact with the model!")

    with gr.Tab("📝 Summarize"):
        text = gr.Textbox(lines=8, placeholder="Paste your long text here...")
        style = gr.Radio(["Default", "Formal", "Casual", "Bullet Points"], label="Style")
        output = gr.Textbox(label="Summary")
        btn = gr.Button("Summarize")
        btn.click(summarize_text, inputs=[text, style], outputs=output)

    with gr.Tab("✍️ Rewrite"):
        text2 = gr.Textbox(lines=5, placeholder="Enter text to rewrite...")
        tone = gr.Radio(["Default", "Professional", "Friendly"], label="Tone")
        output2 = gr.Textbox(label="Rewritten Text")
        btn2 = gr.Button("Rewrite")
        btn2.click(rewrite_text, inputs=[text2, tone], outputs=output2)

    with gr.Tab("❓ Q&A"):
        context = gr.Textbox(lines=6, placeholder="Paste some text to search answers from...")
        question = gr.Textbox(lines=2, placeholder="Ask a question about the text above...")
        answer = gr.Textbox(label="Answer")
        btn3 = gr.Button("Get Answer")
        btn3.click(answer_question, inputs=[context, question], outputs=answer)

demo.launch()
