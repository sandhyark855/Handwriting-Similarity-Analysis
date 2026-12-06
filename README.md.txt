# Machine Learning-Based Handwriting Pattern Similarity Analysis

## 1. Project Overview
This project compares two handwriting samples using a Siamese Convolutional Neural Network (CNN). It extracts handwriting features and calculates the Euclidean distance to determine whether the handwriting patterns are similar or different.

## 2. Objectives
- Preprocess handwriting images.
- Extract handwriting features using a CNN.
- Compare two handwriting samples.
- Classify handwriting patterns as similar or different.
- Develop a web application for interactive comparison.

## 3. Technologies Used
- Python
- PyTorch
- OpenCV
- NumPy
- Pandas
- Streamlit
- Scikit-learn

## 4. Dataset
**IAM Handwriting Database**

The dataset contains handwritten text-line images from multiple writers. It is used to train and evaluate the handwriting similarity model.

## 5. Model Architecture
The project uses a Siamese CNN with two shared-weight branches.

The model:
1. Takes two handwriting images as input.
2. Extracts feature embeddings.
3. Calculates Euclidean distance.
4. Predicts similar or different handwriting patterns using a decision threshold.

## 6. System Architecture

The system follows a sequence of stages to compare two handwriting samples.

1. **Input Layer:** Accepts two handwriting images from the user.
2. **Preprocessing Layer:** Converts images into grayscale, resizes them to 128 × 128 pixels and normalizes pixel values.
3. **Feature Extraction Layer:** Uses a Siamese CNN with shared weights to extract feature embeddings from both images.
4. **Distance Calculation Layer:** Calculates the Euclidean distance between the two feature embeddings.
5. **Decision Layer:** Compares the calculated distance with the validation-selected threshold.
6. **Output Layer:** Displays whether the handwriting patterns are similar or different through the Streamlit application.


![System Architecture](screenshots/system_architecture.png)

### Architecture Flow

Input Images → Preprocessing → Siamese CNN → Feature Embeddings → Euclidean Distance → Threshold Comparison → Similar / Different Result

## 7. Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 83.03% |
| Precision | 78.98% |
| Recall | 90.00% |
| F1-score | 84.13% |


## 8. Application

The Streamlit-based web application allows users to upload two handwriting images and compare their writing patterns.

### Application Features
- Upload two handwriting images in PNG, JPG, or JPEG format.
- Preprocess images by converting them to grayscale, resizing them to 128 × 128 pixels, and normalizing pixel values.
- Extract handwriting features using the trained Siamese CNN model.
- Calculate Euclidean distance between the two image embeddings.
- Compare the distance with the selected threshold to classify the handwriting patterns as similar or different.
- Display the comparison result and distance to the user.

### How to Use
1. Open the Streamlit application.
2. Upload the first handwriting image.
3. Upload the second handwriting image.
4. Click the **Compare Handwriting** button.
5. View the similarity result and distance.

The application also provides an option to clear uploaded images and displays project information and evaluation metrics.

## 9. Project Structure
- `dataset/` – Raw and processed dataset
- `src/` – Python source code
- `models/` – Trained model
- `results/` – Evaluation results
- `screenshots/` – Application screenshots

## 10. Limitations
- Initial training used a subset of the available training pairs.
- Performance may vary with image quality and handwriting variations.
- Similarity prediction does not establish a person's identity.

## 11. Future Enhancements
- Train using more dataset pairs and epochs.
- Improve model generalization.
- Add more evaluation and visualization features.
- Improve the web application interface.

## 12. Conclusion
The project demonstrates how Siamese Neural Networks can be used to compare handwriting patterns through feature extraction and distance-based classification.


## 13. Application Screenshots

### Application Home Page
![Application Home](screenshots/app_home.png)

### Uploaded Handwriting Samples
![Uploaded Samples](screenshots/uploaded_samples.png)

### Similar Handwriting Result
![Similar Result](screenshots/similar_result.png)

### Different Handwriting Result
![Different Result](screenshots/different_result.png)

### Project Information
![About Project](screenshots/about_project.png)