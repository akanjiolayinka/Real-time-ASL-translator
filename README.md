# 🤟 ASL Real-Time Translator

A comprehensive **American Sign Language (ASL) translator** that uses computer vision and machine learning to translate hand gestures into text in real-time.

## 🎯 Project Overview

This project converts ASL hand gestures into text using:
- **MediaPipe** for hand landmark detection (21 points per hand)
- **Machine Learning** models (Random Forest, SVM, CNN) for gesture classification
- **Real-time processing** with temporal smoothing for stable predictions

## 📋 Features

✅ **Phase 1**: Hand tracking with MediaPipe (finger state detection)  
✅ **Phase 2**: ASL alphabet data collection (A-Y, excluding J/Z)  
✅ **Phase 3**: Multi-model training (Traditional ML + Deep Learning)  
✅ **Phase 4**: Real-time translation with sentence building  

## 🚀 Quick Start

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Run Phases Sequentially

**Phase 1 - Test Hand Tracking:**
```powershell
python phase1_hand_tracking/hand_tracker.py
```

**Phase 2 - Collect Training Data:**
```powershell
python phase2_data_collection/data_collector.py
```
- Press **SPACE** to start/pause recording
- Collect 100-200 samples per letter
- Progresses through A, B, C, D, E (first 5 letters)

**Phase 3 - Train Models:**
```powershell
python phase3_model_training/train_classifiers.py
```
- Trains Random Forest, SVM, KNN, Gradient Boosting
- Trains 1D CNN for deep learning
- Saves models to `models/` directory

**Phase 4 - Real-Time Translation:**
```powershell
python phase4_real_time/complete_translator.py
```
- **Q**: Quit
- **C**: Clear sentence
- **S**: Save sentence to file
- **R**: Reset all

### 3. Or Use Master Runner

```powershell
python run_project.py
```

## 📁 Project Structure

```
Real-time-ASL-translator/
├── phase1_hand_tracking/
│   └── hand_tracker.py          # MediaPipe hand detection demo
├── phase2_data_collection/
│   ├── data_collector.py        # Dataset collection tool
│   └── asl_dataset/             # Generated training data
│       ├── alphabet/
│       ├── words/
│       └── metadata/
├── phase3_model_training/
│   └── train_classifiers.py    # Model training pipeline
├── phase4_real_time/
│   └── complete_translator.py  # Live ASL translation
├── models/                      # Trained models (generated)
├── requirements.txt
├── README.md
└── run_project.py              # Master control script
```

## 🧠 Technical Details

### Hand Tracking
- **21 landmarks per hand** (wrist, fingers, joints)
- Normalized 3D coordinates (x, y, z)
- Pixel coordinates for visualization

### Models
- **Random Forest**: 200 trees, balanced weights
- **SVM**: RBF kernel with probability estimates
- **1D CNN**: 3-layer conv + global pooling
- **Ensemble**: Combines RF + CNN predictions

### Real-Time Features
- 30-frame temporal smoothing
- Confidence threshold: 85%
- Auto-spacing after 2-second pauses
- FPS tracking and visualization

## 📊 Performance

- **Accuracy**: ~85-95% (depends on training data quality)
- **FPS**: 20-30 on standard webcam
- **Latency**: <100ms per prediction

## 🛠️ Requirements

- **Python**: 3.8+
- **Webcam**: Required for all phases
- **RAM**: 4GB minimum, 8GB recommended
- **OS**: Windows, macOS, Linux

## 📝 Usage Tips

1. **Good Lighting**: Ensure proper lighting for hand detection
2. **Stable Background**: Plain backgrounds work best
3. **Hand Position**: Keep hand centered in frame
4. **Data Quality**: Collect diverse samples (angles, distances)
5. **Training**: More data = better accuracy

## 🔧 Troubleshooting

**Camera not detected:**
```python
# Change camera index in code
cap = cv2.VideoCapture(1)  # Try 1, 2, etc.
```

**Low FPS:**
- Reduce `max_num_hands` to 1
- Lower `min_detection_confidence`

**Model not found:**
- Run Phase 3 first to train models
- Check `models/` directory exists

## 🎓 ASL Alphabet Reference

```
A-Y supported (J and Z require motion, not included in static gestures)
```

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Add J and Z motion detection
- Expand to common words/phrases
- Mobile deployment (TensorFlow Lite)
- Multi-language support

## 📜 License

MIT License - Free to use and modify

## 🙏 Acknowledgments

- **MediaPipe** - Google's ML solutions
- **OpenCV** - Computer vision library
- **scikit-learn** & **TensorFlow** - ML frameworks

---

**Built with ❤️ for the ASL community**
