# AI Note Organizer 📝✨

A Flask web application that uses a fine-tuned T5 model to automatically organize messy notes into structured, readable format.

## Features

- 🤖 **AI-Powered Organization**: Uses a trained T5-base transformer model (220M parameters)
- 📋 **Smart Structuring**: Automatically formats notes with proper headings, bullets, and sections
- 🎯 **Task Categorization**: Intelligently groups related items together
- ⚡ **Real-time Processing**: Instant note organization through a clean web interface
- 🎨 **Modern UI**: Simple and intuitive interface built with Flask

## Model Details

- **Base Model**: T5-base (220M parameters)
- **Training Data**: 851 examples of unorganized → organized note pairs
- **Task**: Sequence-to-sequence text transformation
- **Training**: Supervised fine-tuning with optimized parameters

## Installation

### Prerequisites

- Python 3.8+
- Git LFS (for model files)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yashpunmiya/NOTES.git
cd NOTES
```

2. Install dependencies:
```bash
pip install -r requirements_app.txt
```

3. Run the application:
```bash
python app.py
```

4. Open your browser and navigate to:
```
http://localhost:5000
```

## Usage

1. Enter your messy, unorganized notes in the input box
2. Click "Organize Notes"
3. Get instantly structured, readable notes!

### Example

**Input:**
```
meeting tomorrow 3pm discuss project timeline ask about budget prepare slides
```

**Output:**
```
Meeting Tomorrow:
• Time: 3pm
• Topics:
  - Discuss project timeline
  - Ask about budget
• Preparation: Prepare slides
```

## Project Structure

```
NOTES/
├── app.py                          # Flask application
├── requirements_app.txt            # Python dependencies
├── templates/
│   └── index.html                  # Web interface
├── notes_organizer_model/          # Trained model (Git LFS)
│   └── notes_organizer_model/
│       ├── model.safetensors       # Model weights (850 MB)
│       ├── config.json
│       ├── tokenizer files
│       └── ...
├── merged_notes_dataset.json       # Training dataset
└── train_notes_organizer_supervised_only.ipynb  # Training notebook
```

## Training Your Own Model

The training notebook is included (`train_notes_organizer_supervised_only.ipynb`). To retrain:

1. Prepare your dataset in the same format as `merged_notes_dataset.json`
2. Open the notebook in Jupyter or Google Colab
3. Run all cells to train a new model
4. The trained model will be saved to `./notes_organizer_model/`

### Training Configuration

- **Model**: T5-base
- **Epochs**: 10
- **Batch Size**: 8 (with gradient accumulation)
- **Learning Rate**: 5e-5
- **Max Input Length**: 256 tokens
- **Max Output Length**: 512 tokens

## Technologies Used

- **Flask**: Web framework
- **Transformers**: HuggingFace library for T5 model
- **PyTorch**: Deep learning framework
- **SentencePiece**: Tokenization
- **Git LFS**: Large file storage for model weights

## Model Performance

Evaluated on test set (20 samples):
- ROUGE-1: ~0.75-0.85
- ROUGE-2: ~0.55-0.65
- ROUGE-L: ~0.70-0.80

## License

MIT License - feel free to use and modify!

## Author

Yash Punmiya

## Acknowledgments

- Built with HuggingFace Transformers
- T5 model by Google Research
- Training performed with supervised learning approach
