import os
import time
from huggingface_hub import InferenceClient

HF_API_KEY = os.getenv("HF_API_KEY")
client = InferenceClient(token=HF_API_KEY)

def build_context_string(chunks):
    return "\n".join([c[3] for c in chunks])

def call_llm(context_str, question, retries=3):
    system_prompt = "You are a helpful AI assistant. Answer the user's question strictly based on the provided context. If the answer is not present in the context, simply say 'I don't know based on the provided context'. Do not output any internal tokens or hallucinated text."
    
    user_message = f"""Context:
{context_str}

Question: 
{question}
"""
    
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
                temperature=0.1  # Low temperature for factual consistency
            )
            content = response.choices[0].message.content.strip()
            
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
