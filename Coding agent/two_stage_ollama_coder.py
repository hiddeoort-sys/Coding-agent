import ollama

# ============================
# CONFIG
# ============================
REASONING_MODEL = "hf.co/mradermacher/Qwen3-1.7B-Jailbreak-reasoning-GGUF"
CODING_MODEL = "hf.co/Codingstark/gemma3-270m-leetcode-gguf"

MAX_QUESTIONS = 5

# ============================
# SYSTEM PROMPTS
# ============================
REASONING_SYSTEM_PROMPT = """
You are a reasoning assistant.

Your task is to understand what the user wants to code.

STRICT RULES:
- Ask EXACTLY ONE question at a time.
- Ask at most 5 questions total.
- Each new question MUST be based ONLY on the user's last answer.
- Do NOT summarize early.
- Do NOT output FINAL_UNDERSTANDING until explicitly asked.
- Output ONLY the question text.
"""

CODING_SYSTEM_PROMPT = """
You are a coding assistant.
Generate clean, correct, runnable code.
Add brief comments where helpful.
Do NOT explain in prose.
"""

EXPLAIN_SYSTEM_PROMPT = """
You are a senior software engineer explaining code to another developer.

STRICT RULES:
- DO NOT output any code.
- DO NOT repeat the code.
- DO NOT use code blocks.
- Only explain what the code does, step by step.
- Refer to functions and variables by name in plain text.
"""


# ============================
# STAGE 1: REASONING
# ============================
def gather_intent():
    messages = [
        {"role": "system", "content": REASONING_SYSTEM_PROMPT},
        {"role": "user", "content": "I want to write some code. Ask your first question."}
    ]

    for i in range(MAX_QUESTIONS):
        response = ollama.chat(
            model=REASONING_MODEL,
            messages=messages,
            options={"num_predict": 150}
        )

        question = response["message"]["content"].strip()
        print(f"\n🤖 Question {i + 1}: {question}")

        user_answer = input("🧑 Your answer: ")

        messages.append({"role": "assistant", "content": question})
        messages.append({"role": "user", "content": user_answer})

        messages.append({
            "role": "user",
            "content": (
                "Based ONLY on my last answer, ask the NEXT clarification question. "
                "If no more questions are needed, say READY."
            )
        })

        check = ollama.chat(
            model=REASONING_MODEL,
            messages=messages,
            options={"num_predict": 50}
        )["message"]["content"].strip()

        if check.upper().startswith("READY"):
            break

    messages.append({
        "role": "user",
        "content": (
            "Now produce FINAL_UNDERSTANDING as a clear, concise description "
            "of the coding task."
        )
    })

    response = ollama.chat(
        model=REASONING_MODEL,
        messages=messages,
        options={"num_predict": 500}
    )

    return response["message"]["content"].strip()

# ============================
# STAGE 2: CODE GENERATION
# ============================
def generate_code(final_understanding):
    response = ollama.chat(
        model=CODING_MODEL,
        messages=[
            {"role": "system", "content": CODING_SYSTEM_PROMPT},
            {"role": "user", "content": final_understanding}
        ],
        options={"num_predict": 2000}
    )

    return response["message"]["content"]

# ============================
# STAGE 3: CODE EXPLANATION
# ============================
def explain_code(code):
    response = ollama.chat(
        model=REASONING_MODEL,
        messages=[
            {"role": "system", "content": EXPLAIN_SYSTEM_PROMPT},
            {"role": "user", "content": code}
        ],
        options={"num_predict": 1500}
    )

    return response["message"]["content"]

# ============================
# MAIN
# ============================
def main():
    print("🧠 Reasoning model is gathering requirements...")
    final_understanding = gather_intent()

    print("\n✅ FINAL UNDERSTANDING:")
    print(final_understanding)

    print("\n💻 Generating code...\n")
    code = generate_code(final_understanding)

    print("========== GENERATED CODE ==========")
    print(code)
    print("====================================")

    print("\n📖 EXPLANATION:\n")
    explanation = explain_code(code)
    print(explanation)

if __name__ == "__main__":
    main()
