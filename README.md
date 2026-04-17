# Data Processing & Data Mining Lab - Comprehensive Analysis

**Course:** Khai Thác Dữ Liệu Và Ứng Dụng (Data Mining & Applications)  
**Year:** 2024-2025 | **School:** HCM City University of Technology

---

## 👥 Thành Viên Nhóm (Team Members)

| MSSV | Họ Tên | Vai Trò |
|------|--------|--------|
| 23122009 | Bàng Mỹ Linh | Tabular Data Processing |
| 23122019 | Phan Huỳnh Châu Thịnh | Text Data Processing |
| 23122015 | Nguyễn Gia Bảo | Image Preprocessing & Augmentation |
| 23122018 | Lại Nguyễn Hồng Thanh | Image EDA |

---

## 📊 Mô Tả Tập Dữ Liệu Gốc (Original Datasets Description)

### 1. **New Plant Diseases Dataset** (Image Data)
- **Source:** Kaggle - New Plant Diseases Dataset Augmented
- **Size:** 87,000+ RGB images
- **Classes:** 38 plant disease categories
- **Format:** JPEG images, various resolutions
- **Train/Valid Split:** 70,295 train | 33,000+ valid
- **Use Case:** Multi-class image classification

### 2. **Adult Census Income Dataset** (Tabular Data)
- **Source:** UCI Machine Learning Repository
- **Records:** 32,561 instances
- **Features:** 14 (6 numeric + 8 categorical)
- **Target:** Income (≤50K vs >50K) - Binary classification
- **Missing Data:** workclass (5.64%), occupation (5.66%), native.country (1.79%)
- **Class Distribution:** Imbalanced (75.9% ≤50K, 24.1% >50K)

### 3. **IMDB Movie Reviews Dataset** (Text Data)
- **Source:** Kaggle - IMDB Dataset of 50K Movie Reviews
- **Records:** 50,000 reviews (balanced)
- **Average Length:** 231 words, 1,550 characters
- **Classes:** positive, negative (1:1 ratio)
- **Language:** English
- **Use Case:** Binary sentiment classification

---

## 📁 Cấu Trúc Thư Mục (Directory Structure)


```
Data_Processing_Lab_DataMining/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies with versions
├── ref.bib                           # Bibliography/References
│
├── notebooks/
│   ├── 01-eda-image.ipynb           # Image EDA: statistics, duplicates, features
│   ├── 02-preprocessing-image.ipynb  # Image preprocessing: resize, color space, augmentation
│   ├── 03-eda-tabular.ipynb         # Tabular EDA: distributions, missing data, correlations
│   ├── 04-preprocessing-tabular.ipynb # Tabular preprocessing: imputation, scaling, encoding
│   └── 05-text-preprocessing.ipynb   # Text EDA & preprocessing: tokenization, vectorization
│
├── data/
│   ├── New Plant Diseases Dataset/   # Image dataset (external)
│   ├── adult.csv                     # Adult Census Income dataset (external)
│   └── IMDB Dataset.csv              # IMDB reviews dataset (external)
│
└── docs/
    ├── Report.pdf                    # Final comprehensive report
    └── presentations/
```

---

## 🔄 Quy Trình Xử Lý Từng Dataset (Data Processing Pipeline)

### 1️⃣ **Image Data Processing Pipeline**

```
Original Images (RGB, various sizes)
           ↓
[01-eda-image.ipynb] ← EDA: class distribution, duplicates, pixel analysis
           ↓
[02-preprocessing-image.ipynb]
           ↓
    Resize (128×128) [Quality metrics: SSIM, PSNR]
           ↓
    Color Space Conversion: RGB → HSV [Ablation: HSV outperforms RGB by 18%]
           ↓
    Normalization: MinMax [0, 1]
           ↓
    (Optional) Data Augmentation [Skip for classical ML, use for CNN]
           ↓
    Final Output: HSV-normalized images (128×128)
           ↓
    Export: Kaggle Dataset (plant-disease-preprocessed-hsv)

```

---

### 2️⃣ **Tabular Data Processing Pipeline**

```
Adult Census Dataset (32,561 records, 14 features)
           ↓
[03-eda-tabular.ipynb] ← EDA: normality tests, correlations, missing data analysis
           ↓
[04-preprocessing-tabular.ipynb]
           ↓
    Missing Data Handling: MICE imputation [Best for numeric features]
           ↓
    Outlier Detection & Removal: IQR method
           ↓
    Feature Scaling: Robust Scaling [Handles non-normal distributions]
           ↓
    Categorical Encoding: Frequency Encoding
           ↓
    Prepare Model-Ready Dataset:
    • Numeric features (Robust scaled)
    • Categorical features (Frequency encoded)
    • Target variable: label (0/1, numeric)
           ↓
    Export: Two CSV files
    • adult_preprocessed_full.csv (with all original columns)
    • adult_preprocessed_model_ready.csv (model-ready format)
```
---

### 3️⃣ **Text Data Processing Pipeline**

```
IMDB Dataset (50,000 reviews, binary sentiment)
           ↓
[05-text-preprocessing.ipynb]
           ↓
    Step 1: Text Cleaning
    • Remove HTML tags, URLs, special characters
    • Lowercase conversion
    Output: review_cleaned
           ↓
    Step 2: Stop Words Removal
    • Use NLTK stopwords list
    Output: review_no_stop
           ↓
    Step 3: Lemmatization
    • Apply WordNet Lemmatizer
    • Preserve semantic meaning
    Output: review_lemma (FINAL TEXT)
           ↓
    Create Preprocessed DataFrame:
    • review_raw: original text
    • review_cleaned: after cleaning
    • review_no_stop: after stopword removal
    • review_lemma: final lemmatized text
    • sentiment: original label (positive/negative)
    • label: numeric label (1/0)
           ↓
    Export: imdb_preprocessed.csv
```


---

## 🚀 Hướng Dẫn Cài Đặt Môi Trường & Chạy Notebook (Installation & Execution Guide)

### Prerequisites
- **Python:** 3.9+
- **OS:** Windows/Linux/macOS
- **GPU:** Optional (for Sentence Transformers)
- **RAM:** 8GB+ recommended

### Các Bước Cài Đặt (Installation Steps)

#### 1. **Clone/Download Project**
```bash
cd Data_Processing_Lab_DataMining
```

#### 2. **Tạo Virtual Environment** (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

#### 3. **Cài Đặt Dependencies**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. **Tải Language Models** (for Text Processing)
```python
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')
nltk.download('wordnet')

import spacy
spacy.cli.download("en_core_web_sm")
```

#### 5. **Khởi Động Jupyter Notebook**
```bash
jupyter notebook
```

---

## 📋 Bảng Phân Công Công Việc (Work Division)

| MSSV | Họ Tên | Phần Đảm Nhiệm | Trạng Thái |
|------|--------|---|---|
| 23122018 | Lại Nguyễn Hồng Thanh | Image EDA (01_EDA_image.ipynb) | 100% ✅ |
| 23122015 | Nguyễn Gia Bảo | Image Preprocessing (02_preprocessing_image.ipynb) | 100% ✅ |
| 23122009 | Bàng Mỹ Linh | Tabular EDA & Preprocessing (03 & 04) | 100% ✅ |
| 23122019 | Phan Huỳnh Châu Thịnh | Text Preprocessing (05_text_preprocessing.ipynb) | 100% ✅ |

---

## 📚 Link Tài Nguyên Ngoài (External Resources)

### 📥 **Datasets**

| Dataset | Link | Type | Size |
|---------|------|------|------|
| **Plant Disease (Original)** | [Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset-augmented) | Image | 87K images |
| **Plant Disease (Preprocessed HSV)** | [Kaggle](https://www.kaggle.com/datasets/phctmtjj/plant-disease-preprocessed-hsv) | Image | HSV, 128×128, normalized |
| **Adult Census (Original)** | [UCI ML](https://archive.ics.uci.edu/dataset/2/adult) | Tabular | 32.5K records |
| **Adult Census (Preprocessed)** | [Kaggle](https://www.kaggle.com/datasets/phctmtjj/adult-census-preprocessed) | Tabular | MICE imputed, scaled, encoded |
| **IMDB Reviews (Original)** | [Kaggle](https://www.kaggle.com/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) | Text | 50K reviews |
| **IMDB Reviews (Preprocessed)** | [Kaggle](https://www.kaggle.com/datasets/phctmtjj/imdb-preprocessed-50k) | Text | Cleaned, lemmatized |

### 💻 **Notebook Versions on Kaggle**

| Notebook | Link | Description |
|----------|------|---|
| **01 - EDA Image** | [Kaggle](https://www.kaggle.com/code/phctmtjj/01-eda-image) | Image exploratory analysis |
| **02 - Preprocessing Image** | [Kaggle](https://www.kaggle.com/code/phctmtjj/02-preprocessing-image) | Image preprocessing & ablation study |
| **03 - EDA Tabular** | [Kaggle](https://www.kaggle.com/code/phctmtjj/03-eda-tabular) | Tabular data analysis |
| **04 - Preprocessing Tabular** | [Kaggle](https://www.kaggle.com/code/phctmtjj/04-preprocessing-tabular) | Tabular preprocessing pipeline |
| **05 - Text Preprocessing** | [Kaggle](https://www.kaggle.com/code/phctmtjj/05-text-preprocessing) | Text cleaning & vectorization |

### 📖 **Library Documentation**

**Image Processing:**
- [Pillow](https://pillow.readthedocs.io/) - Image operations
- [OpenCV](https://docs.opencv.org/) - Computer vision
- [scikit-image](https://scikit-image.org/) - Image algorithms
- [Albumentations](https://albumentations.ai/) - Data augmentation

**Data Processing:**
- [Pandas](https://pandas.pydata.org/docs/) - Data manipulation
- [NumPy](https://numpy.org/doc/) - Numerical computing
- [scikit-learn](https://scikit-learn.org/stable/documentation.html) - Machine learning

**Text Processing:**
- [NLTK](https://www.nltk.org/) - Natural language toolkit
- [spaCy](https://spacy.io/) - NLP library
- [Gensim](https://radimrehurek.com/gensim/) - Word embeddings
- [Sentence-Transformers](https://www.sbert.net/) - Semantic embeddings

---

## 📖 Hướng Dẫn Chạy từng Notebook (How to Run Each Notebook)

### Part 1: Image Data Processing
**File:** `notebooks/01-eda-image.ipynb` → `02-preprocessing-image.ipynb`

**Execution Steps:**
1. Open `01-eda-image.ipynb`
2. Load dataset path (adjust `BASE_DIR` for dataset location)
3. Run cells sequentially for EDA visualizations
4. Proceed to `02-preprocessing-image.ipynb` for preprocessing experiments
5. Review ablation study results for best techniques

**Key Outputs:**
- Class distribution, duplicate detection (via pHash)
- Resize evaluation (SSIM/PSNR metrics)
- Color space comparison (HSV outperforms RGB by 18%)
- Augmentation impact analysis

**Dataset Info:**
- Source: Kaggle - New Plant Diseases Dataset
- Classes: 38 plant disease categories
- Train: 70,295 images | Valid: 33,000+ images
- Format: RGB JPEG, various resolutions

---

### Part 2: Tabular Data Processing
**File:** `notebooks/03-eda-tabular.ipynb` → `04-preprocessing-tabular.ipynb`

**Execution Steps:**
1. Run `03-eda-tabular.ipynb` for EDA
2. Review normality tests (D'Agostino-Pearson) - all non-normal
3. Analyze missing data mechanisms (MAR confirmed)
4. Execute `04-preprocessing-tabular.ipynb` for preprocessing
5. Compare imputation strategies, outlier methods, scaling approaches
6. Evaluate feature selection results

**Key Outputs:**
- Normality: 100% features non-normal (p < 0.001)
- Missing Data: MAR mechanism (workclass ∩ occupation = 99% co-missing)
- Imputation: MICE best for numeric (RMSE=18,971)
- Feature Selection: Top 8-12 features via MI (saturation point)
- Class Imbalance: SMOTE (F1=0.6234) vs Undersampling (F1=0.6239)

**Dataset Info:**
- Source: UCI Machine Learning Repository
- Records: 32,561 | Features: 14 (6 numeric + 8 categorical)
- Target: Income (≤50K: 75.9% | >50K: 24.1%)
- Missing: workclass (5.64%), occupation (5.66%), native.country (1.79%)

---

### Part 3: Text Data Processing
**File:** `notebooks/05-text-preprocessing.ipynb`

**Execution Steps:**
1. Load IMDB dataset
2. Run EDA: word count, character count, Mann-Whitney U test
3. Visualize Word Clouds and Zipf distribution
4. Execute preprocessing pipeline step-by-step
5. Compare tokenization strategies (BPE recommended)
6. Test vectorization methods (BoW, TF-IDF, Word2Vec, Sentence-BERT)

**Key Outputs:**
- Text Characteristics: 50-50 balanced, TTR=4.3% (identical both classes)
- Tokenization Winner: BPE (vocab=9,984, OOV=0.0001%, length=269.75)
- Stemming: Snowball best for Naive Bayes (F1=0.8847, collision=23%)
- Vectorization: TF-IDF best for linear models (F1=0.8350 with SVM)
- Embeddings: Sentence-BERT better clustering (Silhouette=0.0430 vs TF-IDF=0.0017)

**Dataset Info:**
- Source: Kaggle - IMDB Dataset of 50K Movie Reviews
- Records: 50,000 (balanced)
- Avg Length: 231 words, 1,550 characters
- Classes: positive, negative (1:1 ratio)

---

## 📊 Analysis Highlights
| Technique | Impact | Recommendation |
|-----------|--------|---|
| **Color Space (HSV)** | +18.33% accuracy | **Essential** |
| Resize (128×128) | ~1-2% gain | Use for quality |
| Data Augmentation | -25% (kNN) | Skip for classical, use for CNN |
| Normalization | <1% impact | Use Robust Scaling |
| PCA (5 components) | 87% variance retained | Good compression |

### Tabular Data - Preprocessing Pipeline
| Step | Method | Metric |
|------|--------|--------|
| Imputation | Mode/KNN | Accuracy: 0.74-0.92 |
| Outliers | IQR | Detection: 41.7% |
| Scaling | Robust/Quantile | Standardization only |
| Encoding | Frequency | VIF: 6 out of 10 cols <10 |
| Feature Selection | MI | Saturation: k=8-12 |
| Class Balance | SMOTE | F1: 0.6234, AUC: 0.8557 |

### Text Data - Vectorization Comparison
| Method | Vocab Size | Sparsity | Class Separation | F1-Score |
|--------|-----------|----------|------------------|----------|
| BoW | 5,000 | 98.47% | 0.0051 | 0.8340 |
| TF-IDF | 5,000 | 98.39% | 0.0037 | **0.8350** |
| Word2Vec | 100 | 0.00% | 0.0190 | 0.8100 |
| Sentence-BERT | 384 | 0.00% | 0.0300 | 0.7940 |

**Winner:** TF-IDF for interpretability, Sentence-BERT for semantic understanding

---

## 🔬 Statistical Tests Used

### EDA Phase
- **D'Agostino-Pearson Test** - Normality check (non-parametric n > 5000)
- **Mann-Whitney U Test** - Distribution comparison (non-normal data)
- **Kolmogorov-Smirnov Test** - Distribution similarity (KS test)
- **ANOVA** - Between-group variance analysis
- **Chi-square Test** - Categorical association
- **Little's MCAR Test** - Missing data mechanism

### Preprocessing Phase
- **Levene's Test** - Homogeneity of variance after scaling
- **Silhouette Score** - Clustering quality assessment
- **Variance Inflation Factor (VIF)** - Multicollinearity detection
- **Cosine Similarity** - Vector space cluster separation

---

## 💡 Key Insights & Recommendations

### 🎯 Model Selection by Data Type
| Data Type | Best Representation | Recommended Model | Why |
|-----------|-------------------|------------------|-----|
| **Image** | HSV color space | CNN / XGBoost | Color matters most (18% gain) |
| **Tabular** | Frequency encoding | Gradient Boosting | Handles non-normal, categorical well |
| **Text** | TF-IDF (if linear) | Logistic Regression | Interpretable, keyword-driven |
| **Text** | Sentence-BERT | Neural Network | Captures semantics for complex tasks |

### ⚠️ Common Pitfalls to Avoid
1. **Image:** Don't skip color space conversion - naive RGB vs HSV gives 18% difference
2. **Tabular:** Assume normality without testing - 100% of features are non-normal
3. **Tabular:** Delete rows with missing values - MAR mechanism requires imputation
4. **Text:** Use lemmatization without POS tagging - Porter stemming can outperform
5. **General:** Apply augmentation/resampling before train-test split → data leakage

---

## 📈 Performance Benchmarks

### Training Parameters
- **Notebooks:** ~2-4 hours total execution (depending on data sampling)
- **Memory:** 8GB RAM sufficient for all operations
- **GPU:** Optional, improves text embedding generation 10x

### Typical Results
- **Image Classification:** 94%+ accuracy with HSV+KNN on 500 samples
- **Tabular Classification:** 85-90% F1-score with proper feature selection
- **Text Sentiment:** 83-85% F1-score with TF-IDF+SVM

---

## 🛠️ Troubleshooting

### Common Issues

**Issue:** `ModuleNotFoundError: No module named 'imagehash'`
```bash
pip install imagehash pillow
```

**Issue:** spaCy model not found
```bash
python -m spacy download en_core_web_sm
```

**Issue:** Low memory with full dataset
```python
# Use sampling in notebooks
df = pd.read_csv('data.csv').sample(frac=0.1, random_state=42)
```

**Issue:** Slow text embedding computation
```python
# Use GPU if available
model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')
```

---

## 📝 License & Citation

**Course:** Khai Thác Dữ Liệu Và Ứng Dụng (Data Mining & Applications)  
**Institution:** HCM City University of Technology  
**Semester:** 2024-2025

If you use this project for research, please cite:
```bibtex
@lab{DataProcessingLab2024,
  title={Data Processing & Data Mining Lab - Comprehensive Analysis},
  author={Bang My Linh and Phan Huynh Chau Thinh and Nguyen Gia Bao and Lai Nguyen Hong Thanh},
  year={2024-2025},
  school={HCM City University of Technology}
}
```
