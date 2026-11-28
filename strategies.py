"""Prompt templates for the G06 experiment (4 strategies x 3 tasks).

Derived from the team's Experimental_Prompts workbook. Changes were needed only
because the single hand-written input text per task is replaced by dataset examples:
  1. Every strategy ends with the SAME output-format line ("Final answer: ...") so that
     quality can be scored automatically and the format is NOT a confound between strategies.
  2. Sentiment uses 2 labels (Positive/Negative) because SST-2 is binary.
  3. Role personas are task-generic (news summarizer, reading-comprehension assistant,
     sentiment-analysis expert) instead of "environmental topics", because inputs are no
     longer about the environment.
  4. QA/summarization few-shot examples are short and use the same "Final answer:" format.
"""

TASKS = ["Summarization", "Question Answering", "Sentiment Analysis"]
STRATEGIES = ["Zero-shot", "Few-shot", "Chain-of-Thought", "Role-Based"]

FMT = {
    "Summarization": "Write the summary only once, as a last line in the form: Final answer: <your 3-sentence summary>",
    "Question Answering": "Finish with a last line in the form: Final answer: <the shortest phrase from the text that answers the question>",
    "Sentiment Analysis": "Finish with a last line in the form: Final answer: <Positive or Negative>",
}

_S, _Q, _T = "Summarization", "Question Answering", "Sentiment Analysis"

INSTR = {
    (_S, "Zero-shot"): (
        "Summarize the following text in 3 sentences. Include the main ideas and important "
        "information while keeping the summary clear and concise.\n" + FMT[_S]),
    (_S, "Few-shot"): (
        "Summarize the following text in 3 sentences. " + FMT[_S] + "\n\n"
        "Example 1:\nInput: Solar energy uses sunlight to generate electricity. It is a clean energy source that helps reduce pollution.\n"
        "Final answer: Solar energy generates electricity from sunlight and helps reduce environmental pollution.\n\n"
        "Example 2:\nInput: Wind turbines convert wind into electricity. However, their energy production depends on wind availability.\n"
        "Final answer: Wind turbines produce clean electricity, but their performance depends on wind conditions.\n\n"
        "Now summarize the following text in 3 sentences:"),
    (_S, "Chain-of-Thought"): (
        "Analyze the main ideas and important information in the following text. Organize the key points "
        "logically, then provide a clear and concise summary in 3 sentences. Briefly explain the main points "
        "before presenting the final summary.\n" + FMT[_S]),
    (_S, "Role-Based"): (
        "You are a professional news summarizer. Your task is to summarize the following text in 3 sentences. "
        "Focus on the main ideas, important facts, and key points. Use clear and objective language.\n" + FMT[_S]),

    (_Q, "Zero-shot"): (
        "Answer the following question using only the information provided in the text. "
        "Provide a clear and accurate answer.\n" + FMT[_Q]),
    (_Q, "Few-shot"): (
        "Answer the following questions using only the information provided in the text. " + FMT[_Q] + "\n\n"
        "Example 1:\nQuestion: What causes greenhouse gases to increase?\nFinal answer: burning fossil fuels\n\n"
        "Example 2:\nQuestion: How can climate change affect agriculture?\nFinal answer: reduced crop production\n\n"
        "Now answer the following question:"),
    (_Q, "Chain-of-Thought"): (
        "Identify the relevant information in the following text, reason about it step by step, and then answer "
        "the question. Include a brief explanation of the main points.\n" + FMT[_Q]),
    (_Q, "Role-Based"): (
        "You are an expert reading-comprehension assistant. Answer the following question using only the "
        "information provided in the text. Be clear and accurate.\n" + FMT[_Q]),

    (_T, "Zero-shot"): (
        "Analyze the sentiment of the following text. Classify it into one of these categories: Positive or Negative. "
        "Provide the sentiment category and a brief explanation of your choice.\n" + FMT[_T]),
    (_T, "Few-shot"): (
        "Analyze the sentiment of the following text and classify it as Positive or Negative. " + FMT[_T] + "\n\n"
        "Example 1:\nText: The new smartphone is excellent. It works quickly and has a beautiful design.\nFinal answer: Positive\n\n"
        "Example 2:\nText: The service was disappointing. The staff were rude, and the food was cold.\nFinal answer: Negative\n\n"
        "Now analyze the following text."),
    (_T, "Chain-of-Thought"): (
        "Analyze the positive and negative opinions expressed in the following text. Determine the overall sentiment "
        "and classify it as Positive or Negative. Briefly explain the main factors behind your classification.\n" + FMT[_T]),
    (_T, "Role-Based"): (
        "You are a professional sentiment analysis expert. Analyze the following text and classify its overall "
        "sentiment as Positive or Negative. Consider the opinions and emotional expressions in the text. "
        "Provide the sentiment category and a brief explanation.\n" + FMT[_T]),
}


def build_prompt(task, strategy, ex):
    instr = INSTR[(task, strategy)]
    if task == _Q:
        body = f"Text:\n{ex['input']}\n\nQuestion: {ex['question']}"
    else:
        body = f"Text:\n{ex['input']}"
    return f"{instr}\n\n{body}"
