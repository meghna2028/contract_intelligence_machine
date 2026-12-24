from datasets import load_dataset
import base64
from pathlib import Path

# Load only the first 5 contracts
ds = load_dataset("dvgodoy/CUAD_v1_Contract_Understanding_PDF", split="train[:5]")

# Use forward slash or raw string for Windows
output_dir = Path("data/contracts")
output_dir.mkdir(parents=True, exist_ok=True)   # parents=True is important

for i, row in enumerate(ds):
    file_name = row["file_name"]
    
    # Clean the filename
    safe_name = file_name.replace("/", "_").replace("\\", "_")
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"

    pdf_bytes = base64.b64decode(row["pdf_bytes_base64"])
    
    out_path = output_dir / safe_name
    with open(out_path, "wb") as f:
        f.write(pdf_bytes)
    
    print(f"Saved: {out_path}")

print("\nDone! 5 PDF files are in the folder: data/contracts")