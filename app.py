"""
Flask Todo App with AI Note Organizer
Uses trained T5 model to organize messy notes into structured format
"""

from flask import Flask, render_template, request, jsonify
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import os

app = Flask(__name__)

# Load the trained model
# Check for nested model folder structure
if os.path.exists('notes_organizer_model/notes_organizer_model'):
    MODEL_PATH = 'notes_organizer_model/notes_organizer_model'
elif os.path.exists('notes_organizer_model'):
    MODEL_PATH = 'notes_organizer_model'
else:
    print("ERROR: Model folder not found!")
    print("Please ensure your model is in 'notes_organizer_model/' directory")
    exit(1)

print("Loading model... This may take a moment...")
print(f"Model path: {MODEL_PATH}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

print("✓ Model loaded successfully!")


def format_output(text):
    """Format model output with proper line breaks and bold markers"""
    # Replace dash separators with newlines and add bullet formatting
    text = text.replace(' - ', '\n• ')
    
    # Clean up any multiple newlines
    while '\n\n' in text:
        text = text.replace('\n\n', '\n')
    
    return text.strip()


def organize_note(unorganized_text):
    """
    Use the trained model to organize unstructured notes
    """
    # Prepare input
    input_text = f"organize and structure these notes: {unorganized_text}"
    input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)
    
    # Generate organized output
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=512,
            min_length=20,
            num_beams=8,
            length_penalty=1.2,
            early_stopping=True,
            no_repeat_ngram_size=3,
            repetition_penalty=1.5,
            temperature=0.9,
        )
    
    # Decode and return
    organized = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # Format with proper line breaks and bold markers
    organized = format_output(organized)
    return organized


@app.route('/')
def index():
    """Home page with the todo organizer interface"""
    return render_template('index.html')


@app.route('/organize', methods=['POST'])
def organize():
    """API endpoint to organize notes"""
    try:
        data = request.json
        unorganized_text = data.get('text', '').strip()
        
        if not unorganized_text:
            return jsonify({
                'success': False,
                'error': 'Please enter some text to organize'
            }), 400
        
        # Use the model to organize the text
        organized_text = organize_note(unorganized_text)
        
        return jsonify({
            'success': True,
            'original': unorganized_text,
            'organized': organized_text
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model': 'loaded'})


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 AI Note Organizer - Flask App")
    print("="*60)
    print("📝 Open your browser and go to: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
