# ExplainMyXray 🩺

**AI-Powered Chest X-ray Interpretation with Disease Localization — Built on Google MedGemma-4B**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Medical AI](https://img.shields.io/badge/Medical-AI-red.svg)]()
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF.svg)](https://www.kaggle.com/)
[![MedGemma](https://img.shields.io/badge/Google-MedGemma--4B-4285F4.svg)]()

> **Kaggle MedGemma Impact Challenge Submission** — Democratizing medical imaging analysis with AI

---

## 🎯 Overview

**ExplainMyXray** is an AI-powered chest X-ray interpretation system that helps patients and healthcare providers understand radiological findings. Built on Google's state-of-the-art **MedGemma-4B** medical large language model, it provides:

- **Disease Detection**: Identifies 14 common thoracic pathologies
- **Spatial Localization**: Highlights disease regions on X-ray images
- **Plain Language Explanations**: Translates medical jargon into patient-friendly language
- **Severity Assessment**: Quantifies disease progression and urgency

### 🚨 Problem Statement

- **3.6 billion** chest X-rays performed globally each year
- **Shortage of radiologists** in rural and developing regions
- **Long wait times** for radiology reports (24-72 hours)
- **Language barriers** - medical reports are too complex for patients

**ExplainMyXray bridges this gap** by providing instant, accurate, and understandable chest X-ray analysis.

---

## ✨ Key Features

### 🔍 Multi-Disease Detection

Generates a structured FINDINGS / LOCATIONS / IMPRESSION report from a chest X-ray. The model was fine-tuned on PadChest labels (see [docs/method.md](docs/method.md)); the set of findings it can name is not fixed to a 14-class list.

### 📍 Disease Localization

- **Bounding Box Generation**: Draws boxes around disease regions
- **Anatomical Region Mapping**: "Right lower lobe pneumonia" not just "pneumonia detected"

### 🗣️ Natural Language Reporting

Transforms this:
> "Bilateral perihilar opacities consistent with pulmonary edema. Cardiomegaly present."

Into this:
> "The X-ray shows fluid buildup in both lungs (pulmonary edema) and an enlarged heart (cardiomegaly). This may indicate heart failure. Please consult a cardiologist urgently."

### 📊 Confidence Scoring

- Outputs probability scores for each finding
- Risk stratification: Low / Medium / High urgency
- Recommends next steps based on severity

---

## 🏗️ Architecture

```
Chest X-ray image
      |
      v
MedGemma-4B (google/medgemma-4b-it, QLoRA adapter)
  PaliGemma-style: Medical SigLIP vision encoder + Gemma 3 decoder
      |
      v
Structured report: FINDINGS / LOCATIONS / IMPRESSION
(LOCATIONS uses the model's native <loc> tokens for bounding boxes)
      |
      v
Patient-friendly explanation
```

See [docs/architecture.md](docs/architecture.md) for the fine-tuning phases.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Model** | Google MedGemma-4B (`google/medgemma-4b-it`) with a QLoRA adapter |
| **Backend** | FastAPI, Python 3.10+ |
| **ML Framework** | PyTorch 2.0+, Hugging Face Transformers |

---

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.10+
CUDA-enabled GPU (recommended for inference)
4GB+ VRAM
```

### Installation

```bash
# Clone the repository
git clone https://github.com/muhammedsayeedurrahman/ExplainMyXray.git
cd ExplainMyXray

# Create conda environment
conda create -n explainmyxray python=3.10
conda activate explainmyxray

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt

# Download pre-trained weights
python scripts/download_weights.py
```

### Download Pre-trained Models

```bash
# Models will be downloaded to ./models/
# - densenet121_chestxray.pth (Disease classification)
# - faster_rcnn_localization.pth (Disease localization)
# - medgemma_finetuned.pth (Report generation)
```

### Run Inference

```bash
# Analyze a single X-ray image
python inference.py --image path/to/xray.png --output report.json

# Launch web interface
python app.py
# Visit http://localhost:5000
```

---

## 📖 Usage Example

### Python API

```python
from explainmyxray import XRayAnalyzer

# Initialize the model
analyzer = XRayAnalyzer(
    device='cuda',
    classification_model='models/densenet121_chestxray.pth',
    localization_model='models/faster_rcnn_localization.pth',
    llm_model='google/medgemma-4b'
)

# Analyze X-ray
results = analyzer.analyze('chest_xray.png')

print("Detected Diseases:")
for disease, confidence in results['diseases'].items():
    if confidence > 0.5:
        print(f"  - {disease}: {confidence:.2%}")

print("\nPatient-Friendly Report:")
print(results['explanation'])

print("\nVisualization saved to:")
print(results['visualization_path'])
```

### Output Example

```json
{
  "diseases": {
    "Pneumonia": 0.87,
    "Consolidation": 0.72,
    "Effusion": 0.15
  },
  "localizations": [
    {
      "disease": "Pneumonia",
      "bbox": [120, 200, 350, 420],
      "location": "Right lower lobe"
    }
  ],
  "severity": "HIGH",
  "explanation": "The X-ray shows signs of pneumonia (infection) in the right lower part of the lung. The white cloudy area indicates fluid and inflammation. This requires immediate medical attention and antibiotics. Please see a doctor within 24 hours.",
  "recommendations": [
    "Consult pulmonologist immediately",
    "Start antibiotic treatment",
    "Follow-up X-ray in 2 weeks"
  ]
}
```

---

## 📊 Results

Figures come from [docs/results.md](docs/results.md). They are training-run results recorded by the author, not an independent evaluation, and the evaluation outputs are not committed.

| Item | Result |
|------|--------|
| Phase 1 data | 34,614 PadChest X-rays (train 31,152 / val 1,731 / test 1,731) |
| Phase 1 token accuracy | 84.53% |
| Phase 2 data | Indiana University CXR bounding-box annotations |
| Spatial generalisation | Three qualitative checks (normal lungs, unseen right-lung pathology, cardiomegaly); no IoU or recall figure is recorded |

Earlier versions of this README listed AUC-ROC, IoU, radiologist ratings and Kaggle leaderboard ranks. Nothing in the repository supports them, so they were removed.

> Research prototype. Not a medical device and not for clinical decisions.

---

## 🎨 Demo

### Web Interface

<div align="center">
  <img src="docs/images/upload_screen.png" alt="Upload Screen" width="600"/>
  <img src="docs/images/results_visualization.png" alt="Results" width="600"/>
  <img src="docs/images/heatmap.png" alt="Attention Heatmap" width="600"/>
</div>

### Live Demo

Try it out: [https://explainmyxray.demo.com](https://explainmyxray.demo.com) _(placeholder link)_

---

## 🗺️ Roadmap

- [x] Multi-disease classification (14 pathologies)
- [x] Disease localization with bounding boxes
- [x] MedGemma-4B integration for report generation
- [ ] Support for lateral X-ray views
- [ ] Multilingual reports (Hindi, Spanish, Mandarin)
- [ ] Integration with PACS systems
- [ ] Mobile app (iOS & Android)
- [ ] DICOM metadata extraction and analysis
- [ ] Longitudinal analysis (compare X-rays over time)

---

## ⚠️ Disclaimer

**This tool is for educational and research purposes only. It is NOT a substitute for professional medical diagnosis.**

- Always consult a qualified radiologist or physician
- Do not make treatment decisions based solely on AI output
- This model has not been FDA-approved or clinically validated
- Use only as a supplementary tool, not a primary diagnostic method

---

## 🤝 Contributing

Contributions welcome! Areas of interest:

- Improving localization accuracy
- Adding support for more diseases
- Multilingual report generation
- Integration with EHR systems
- Clinical validation studies

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## 📄 License

MIT License - See [LICENSE](LICENSE) for details.

**Medical Disclaimer**: This software is provided "as is" without warranty. Always consult medical professionals.

---

## 👤 Author

**Muhammed Sayeedur Rahman**

- GitHub: [@muhammedsayeedurrahman](https://github.com/muhammedsayeedurrahman)
- Email: muhammedsayeedurrahman@gmail.com
- LinkedIn: [Your Profile]

---

## 🙏 Acknowledgments

- **Google Research** for MedGemma-4B
- **Kaggle** for hosting the MedGemma Impact Challenge

---

## 📚 References

1. Google Research (2024). MedGemma: Medical Large Language Models

---

<div align="center">

**Making Medical Imaging Accessible to Everyone 🌍**

⭐ **Star this repo** if ExplainMyXray can help improve healthcare access!

[Report Bug](https://github.com/muhammedsayeedurrahman/ExplainMyXray/issues) · [Request Feature](https://github.com/muhammedsayeedurrahman/ExplainMyXray/issues) · [Read Paper](https://arxiv.org/placeholder)

</div>
