import os
import time
from huggingface_hub import InferenceClient

HF_API_KEY = os.getenv("HF_API_KEY")
client = InferenceClient(token=HF_API_KEY)

def build_context_string(chunks):
    return "\n".join([c[3] for c in chunks])

def call_llm(context_str, question, retries=3):
    system_prompt = """You are a strict text processing engine. You must answer ONLY using the exact facts found in the provided text.
    
    RULES:
    1. Do NOT use outside knowledge (like expanding acronyms).
    2. Do NOT explain things that are not defined.
    3. Anwer clearly and concisely.

    EXAMPLES:
    Context: "Bob likes apples. The sky is blue."
    Question: "What follows Bob?"
    Answer: "likes apples."

    Context: "AWS is a cloud provider."
    Question: "What is AWS?"
    CORRECT Answer: "AWS is a cloud provider."
    WRONG Answer: "AWS (Amazon Web Services) is a cloud provider." (Do not add 'Amazon Web Services').

    Context: "EC2 is a virtual machine."
    Question: "What is EC2?"
    CORRECT Answer: "EC2 is a virtual machine."
    WRONG Answer: "EC2 stands for Elastic Compute Cloud." (Do not add definitions not in text).
    """
    
    user_message = f"""Context:
{context_str}

Question: 
{question}

Constraint: Answer strictly using the provided context."""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]
    
    for i in range(retries):
        try:
            response = client.chat_completion(
                messages=messages,
                model="HuggingFaceH4/zephyr-7b-beta",
                max_tokens=150,
                temperature=0.01  # Near zero for deterministic output
            )
            content = response.choices[0].message.content.strip()
            
            # Post-processing: specific prefix removal
            if content.lower().startswith("answer:"):
                content = content[7:].strip()
            elif content.lower().startswith("answer"):
                content = content[6:].strip()

            # Post-processing: Cut off if the model starts generating a new question
            stop_markers = ["\nQuestion:", "Question:", "\nContext:"]
            for marker in stop_markers:
                if marker in content:
                    content = content.split(marker)[0].strip()
            
            # Clean up potential artifacts if any remain
            if "[/ASS]" in content:
                content = content.replace("[/ASS]", "").strip()
            
            return content
        except Exception as e:
            print(f"LLM Request failed: {e}")
            time.sleep(1)

    return "I don't know based on the provided context"
