# Pathology Language and Image Pre-Training (PLIP)

Pathology Language and Image Pre-Training (PLIP) is the first vision and language foundation model for Pathology AI. PLIP is a large-scale pre-trained model that can be used to extract visual and language features from pathology images and text description.
The model is a fine-tuned version of the original CLIP model.


![PLIP](assets/banner.png "A visual–language foundation model for pathology AI")


## Resources
- 📚 [Official Demo](https://huggingface.co/spaces/vinid/webplip)
- 📚 [PLIP on HuggingFace](https://huggingface.co/vinid/plip)
- 📚 [Paper](https://www.nature.com/articles/s41591-023-02504-3)


### Internal API Usage

```python
    from plip.plip import PLIP
    import numpy as np
    
    plip = PLIP('vinid/plip')
    
    # we create image embeddings and text embeddings
    image_embeddings = plip.encode_images(images, batch_size=32)
    text_embeddings = plip.encode_text(texts, batch_size=32)
    
    # we normalize the embeddings to unit norm (so that we can use dot product instead of cosine similarity to do comparisons)
    image_embeddings = image_embeddings/np.linalg.norm(image_embeddings, ord=2, axis=-1, keepdims=True)
    text_embeddings = text_embeddings/np.linalg.norm(text_embeddings, ord=2, axis=-1, keepdims=True)
```

### HuggingFace API Usage

```python

    from PIL import Image
    from transformers import CLIPProcessor, CLIPModel
    
    model = CLIPModel.from_pretrained("vinid/plip")
    processor = CLIPProcessor.from_pretrained("vinid/plip")
    
    image = Image.open("images/image1.jpg")
    
    inputs = processor(text=["a photo of label 1", "a photo of label 2"],
                       images=image, return_tensors="pt", padding=True)
    
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image  # this is the image-text similarity score
    probs = logits_per_image.softmax(dim=1)  
    print(probs)
    image.resize((224, 224))

```

### Citation

If you use PLIP in your research, please cite the following paper:

```bibtex
    @article{huang2023visual,
    title={A visual--language foundation model for pathology image analysis using medical Twitter},
    author={Huang, Zhi and Bianchi, Federico and Yuksekgonul, Mert and Montine, Thomas J and Zou, James},
    journal={Nature Medicine},
    pages={1--10},
    year={2023},
    publisher={Nature Publishing Group US New York}
}
```

### Acknowledgements

The internal API has been **copied** from FashionCLIP.

## Quick start — environment & loading the pretrained model

Follow these steps to create an isolated `venv`, install dependencies (including a safe numpy 1.x), and load the pretrained `vinid/plip` model.

1. Create and activate a venv (macOS / zsh):

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Upgrade pip and install requirements (this project includes a `requirements.txt`):

```bash
pip install --upgrade pip
# use numpy<2 to avoid incompatibilities with compiled extensions
pip install "numpy<2"
pip install -r requirements.txt
pip install .
```

3. (Optional) If you use Jupyter, install an ipykernel for this venv so you can select it as a kernel:

```bash
pip install ipykernel
python -m ipykernel install --user --name plip-venv --display-name "plip venv"
```

4. Load the pretrained model

- Internal API (recommended for this repo):

```python
from plip.plip import PLIP
import numpy as np

# create PLIP instance (will download/load weights from HuggingFace if needed)
plip = PLIP('vinid/plip')

# encode images and texts
# images: list[PIL.Image.Image] or list[str] (paths)
# texts: list[str]
image_embeddings = plip.encode_images(images, batch_size=32)
text_embeddings = plip.encode_text(texts, batch_size=32)

# normalize
image_embeddings = image_embeddings / np.linalg.norm(image_embeddings, axis=-1, keepdims=True)
text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=-1, keepdims=True)
```

- HuggingFace Transformers API (alternative):

```python
from transformers import CLIPModel, CLIPProcessor
from PIL import Image

model = CLIPModel.from_pretrained('vinid/plip')
processor = CLIPProcessor.from_pretrained('vinid/plip')

image = Image.open('images/image1.jpg')
inputs = processor(text=["a photo of label 1"], images=image, return_tensors='pt', padding=True)
outputs = model(**inputs)
logits_per_image = outputs.logits_per_image
probs = logits_per_image.softmax(dim=1)
print(probs)
```

Notes:
- Model files are cached by the HuggingFace hub (default: `~/.cache/huggingface/`). Use `du -sh ~/.cache/huggingface/hub` to see total size.
- If you need to clear cache for a model, remove the model folder under `~/.cache/huggingface/hub/models--<owner>--<repo>` or use `rm -rf ~/.cache/huggingface/hub` to clear all cached models (backup first if needed).
