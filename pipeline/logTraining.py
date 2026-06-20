import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def log_epoch_run(logfile, epoch, train_loss, val_loss):
    print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f}")
      
    with open(logfile, "a", encoding="utf-8") as f:
        f.write(f"Epoch {epoch+1}: train_loss={train_loss:.4f} ")
        f.write(f"val_loss={val_loss:.4f}")

def log_training_run(logfile, path, total_time, max_mem_gb= None ):
    with open(logfile, "a", encoding="utf-8") as f:
        f.write(f"\nTime to finish {path}: {(total_time/60):.2f} mins")
        
        if max_mem_gb is not None:
            f.write(f"Max memory allocated: {max_mem_gb:.2f} GB")
        
        f.write("\n\n")
         
def log_text_gen(logfile, model_name, input_text, types_gens, decoded_texts):
   with open(logfile, "a",encoding="utf-8") as f:
        print(f"\n\n{50*'='}\n{22*' '}{model_name}\n{50*'='}")
        print("\nInput text:", input_text)
        f.write(f"\n\n{50*'='}\n{22*' '}{model_name}\n{50*'='}")
        f.write(f"\nInput text: {input_text}" )
        for i in range(0, len(types_gens)):
            print(f"Output {types_gens[i]} text: {decoded_texts[i]}")
            f.write(f"Output {types_gens[i]} text: {decoded_texts[i]}")
        print(f"\n\n{50*'='}\n{22*' '}END {model_name}\n{50*'='}")
        f.write(f"\n\n{50*'='}\n{22*' '}END {model_name}\n{50*'='}")