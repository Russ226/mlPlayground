import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
from pipeline.gptModel import GPTModel
from pipeline.constants import load_checkpoint, tokenizer, create_log, EOT, EOS_ID
from pipeline.config import GPT_CONFIG, GPT_CONFIG_100M
from textGeneration import gen_text_simple_cached, gen_text_beam, generate_text_nucleus_cached
from pipeline.logTraining import log_text_gen

gpt_path = ["C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt", GPT_CONFIG, "GPT 27M"]
gpt100m_path = ["C:/Users/russ2/Desktop/PdfTokenizer/training/attempt100M/gpt_checkpoint_best.pt", GPT_CONFIG_100M,  "GPT 100M"]
model_paths = [gpt_path, gpt100m_path] 
MAX_NEW_TOKENS = 100

def run_test1():
    logfile = create_log("text_gen_compare_")
    device = "cpu"
    
    start_context = "how to bring down the house?"
    encoded = tokenizer.encode(start_context, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)
    for mp in model_paths:
        model = GPTModel(mp[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
        model, optimizer, _, _ = load_checkpoint(model, optimizer, mp[0], device)
        
        token_ids = gen_text_simple_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_k=4, eos_id= EOS_ID)
        
        token_ids_beam = gen_text_beam(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, beam_size=8, context_size=None, eos_id=EOS_ID)
        
        token_ids_nucleus = generate_text_nucleus_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_p=0.9, eos_id=EOS_ID)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())
        decoded_text_beam = tokenizer.decode(token_ids_beam.squeeze(0).tolist())
        decoded_text_nucleus = tokenizer.decode(token_ids_nucleus.squeeze(0).tolist())
        
        log_text_gen(logfile, gpt_path[2], start_context, ["text_simple_cached", "text_beam", "text_nucleus_cached"], [decoded_text, decoded_text_beam, decoded_text_nucleus])

        

        
if __name__ == "__main__":
    run_test1()    