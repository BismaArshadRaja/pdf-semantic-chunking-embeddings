import os
import json
import pandas as pd
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from tqdm import tqdm  # Used to display a progress bar

def pdf_to_embeddings_csv_free(pdf_path, csv_path, chunk_size=1000, chunk_overlap=200):
    """
    Reads text from a PDF, splits it into overlapping chunks, 
    generates vector embeddings for FREE using a local AI model, 
    and saves everything into a CSV file.
    """
    # 1. Check if the file exists
    if not os.path.exists(pdf_path):
        print(f"Error: The file '{pdf_path}' was not found in this folder. Please check the spelling.")
        return

    print(f"Step 1: Extracting text from '{pdf_path}'...")
    # 2. Extract text from PDF
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
            
    if not full_text.strip():
        print("Error: No text could be extracted from the PDF.")
        return

    print("Step 2: Splitting text into parts/chunks...")
    # 3. Split the text into parts (chunks)
    parts = []
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        chunk = full_text[start:end]
        parts.append(chunk.strip())
        start += (chunk_size - chunk_overlap)

    print("Step 3: Loading free AI Model (all-MiniLM-L6-v2)...")
    # 4. Load a popular free embedding model from Hugging Face
    # It will download automatically on the first run (takes 2-3 seconds) and run offline after that.
    model = SentenceTransformer('all-MiniLM-L6-v2')

    data_records = []

    print(f"Step 4: Generating embeddings for {len(parts)} parts...")
    # 5. Run a for-loop to convert each text part into a vector
    for i, part in enumerate(tqdm(parts, desc="Processing Chunks")):
        if not part.strip():
            continue
            
        try:
            # Generate the embedding vector locally on your computer
            embedding_vector = model.encode(part).tolist()
            
            # Append the text and vector representation to our data list
            data_records.append({
                "chunk_id": i + 1,
                "original_text": part,
                "embedding": json.dumps(embedding_vector)  # Converts the list into a clean string for CSV storage
            })
            
        except Exception as e:
            print(f"\nError processing part {i + 1}: {e}")

    print("Step 5: Saving data to CSV file...")
    # 6. Save the records into a CSV file using Pandas
    df = pd.DataFrame(data_records)
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"\nSuccess! Your file has been saved to: '{csv_path}'")

# --- Run configuration ---
if __name__ == "__main__":
    # Ensure the name matches your exact file name (case-sensitive)
    input_file = "Ocean_ecogeochemistry_A_review.pdf"
    output_file = "ocean_review_free_embeddings.csv"
    
    pdf_to_embeddings_csv_free(input_file, output_file)