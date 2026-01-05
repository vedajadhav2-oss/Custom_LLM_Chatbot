# ================================
# IMPORT LIBRARIES
# ================================

import gradio as gr
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# ================================
# LOAD FINE-TUNED MODEL
# ================================

tokenizer = GPT2Tokenizer.from_pretrained("./my_llm")
model = GPT2LMHeadModel.from_pretrained("./my_llm")

# ================================
# CHAT FUNCTION
# ================================

def chat(prompt):
    """
    Takes user input and generates AI response
    """

    input_text = f"Human: {prompt}\nAI:"
    input_ids = tokenizer.encode(input_text, return_tensors="pt")

    output_ids = model.generate(
        input_ids,
        max_length=150,
        pad_token_id=tokenizer.eos_token_id,
        temperature=0.7,
        top_p=0.9
    )

    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return response.split("AI:")[-1].strip()

# ================================
# GRADIO INTERFACE
# ================================

demo = gr.Interface(
    fn=chat,
    inputs=gr.Textbox(lines=2, placeholder="Ask something..."),
    outputs="text",
    title="🤖 My Own Fine-Tuned LLM Chatbot",
    description="This chatbot uses my custom fine-tuned language model"
)

demo.launch()
