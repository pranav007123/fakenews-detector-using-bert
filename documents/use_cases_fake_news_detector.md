# USE CASES - FAKE NEWS DETECTOR

## 1. NEWS ANALYSIS

### 1.1 Text Input Analysis
- **Use Case ID**: FN_01
- **Use Case Name**: Analyze Text Input
- **Description**: Allows users to input news text directly and get instant fake news classification.
- **Primary Actor**: User
- **Secondary Actor**: None
- **Precondition**: User has access to the web application.
- **Postcondition**: Classification result with confidence score is displayed.

**Main Flow:**
1. User opens the fake news detector web application.
2. User selects "Text Input" option.
3. User enters or pastes news text into the input field.
4. User clicks "Analyze" button.
5. System processes the text through BERT model.
6. System displays classification result (Real/Fake) with confidence score.
7. System shows confidence bar visualization.

**Alternative Flows:**
- Empty text input: System shows error message "Please enter some text to analyze."
- Text too long: System truncates text and shows warning.
- Model loading error: System displays "Model not available" message.

### 1.2 URL Input Analysis
- **Use Case ID**: FN_02
- **Use Case Name**: Analyze URL Input
- **Description**: Allows users to input news article URLs for automatic content extraction and analysis.
- **Primary Actor**: User
- **Secondary Actor**: None
- **Precondition**: User has access to the web application and a valid news URL.
- **Postcondition**: Extracted content is analyzed and classification result is displayed.

**Main Flow:**
1. User opens the fake news detector web application.
2. User selects "URL Input" option.
3. User enters a news article URL.
4. User clicks "Analyze" button.
5. System fetches content from the URL.
6. System extracts text content from the webpage.
7. System processes the extracted text through BERT model.
8. System displays classification result with confidence score.

**Alternative Flows:**
- Invalid URL: System shows error "Please enter a valid URL."
- URL not accessible: System shows error "Unable to access the URL."
- No text content found: System shows error "No readable content found on this page."

## 2. MODEL MANAGEMENT

### 2.1 Model Training
- **Use Case ID**: FN_03
- **Use Case Name**: Train Model
- **Description**: Allows developers to train the BERT model on the fake news dataset.
- **Primary Actor**: Developer
- **Secondary Actor**: None
- **Precondition**: Dataset is prepared and dependencies are installed.
- **Postcondition**: Trained model is saved and ready for use.

**Main Flow:**
1. Developer runs the training script.
2. System loads the prepared dataset.
3. System initializes BERT model with pre-trained weights.
4. System trains the model on the dataset.
5. System saves the trained model and tokenizer.
6. System displays training metrics and completion status.

**Alternative Flows:**
- Insufficient memory: System shows error and suggests reducing batch size.
- Dataset not found: System prompts to run dataset preparation first.
- Training interrupted: System saves checkpoint and allows resume.

### 2.2 Model Loading
- **Use Case ID**: FN_04
- **Use Case Name**: Load Model
- **Description**: Loads the trained BERT model for making predictions.
- **Primary Actor**: System
- **Secondary Actor**: None
- **Precondition**: Trained model files exist in the specified directory.
- **Postcondition**: Model is loaded and ready for inference.

**Main Flow:**
1. Application starts up.
2. System attempts to load model from saved directory.
3. System loads BERT tokenizer.
4. System loads trained BERT model.
5. System loads label encoder.
6. System verifies model is ready for inference.

**Alternative Flows:**
- Model files missing: System shows error "No trained model found."
- Corrupted model files: System shows error "Model files are corrupted."
- Memory insufficient: System shows error "Insufficient memory to load model."

## 3. DATASET MANAGEMENT

### 3.1 Dataset Preparation
- **Use Case ID**: FN_05
- **Use Case Name**: Prepare Dataset
- **Description**: Combines and prepares the fake and real news datasets for training.
- **Primary Actor**: Developer
- **Secondary Actor**: None
- **Precondition**: Raw dataset files (Fake.csv, True.csv) are available.
- **Postcondition**: Processed dataset files are ready for training.

**Main Flow:**
1. Developer runs the dataset preparation script.
2. System loads Fake.csv and True.csv files.
3. System combines the datasets with appropriate labels.
4. System cleans and preprocesses the text data.
5. System splits data into training and testing sets.
6. System saves processed datasets to data/ folder.

**Alternative Flows:**
- Missing dataset files: System shows error "Dataset files not found."
- Corrupted data: System shows error "Dataset files are corrupted."
- Insufficient data: System shows warning about small dataset size.

### 3.2 Dataset Validation
- **Use Case ID**: FN_06
- **Use Case Name**: Validate Dataset
- **Description**: Validates the quality and balance of the prepared dataset.
- **Primary Actor**: Developer
- **Secondary Actor**: None
- **Precondition**: Dataset preparation is completed.
- **Postcondition**: Dataset statistics and quality report are generated.

**Main Flow:**
1. Developer runs dataset validation.
2. System loads the prepared dataset.
3. System analyzes data distribution (real vs fake).
4. System checks for missing or corrupted entries.
5. System generates statistics report.
6. System displays dataset quality metrics.

**Alternative Flows:**
- Unbalanced dataset: System shows warning about class imbalance.
- High missing data: System shows warning about data quality.
- Duplicate entries: System shows warning about duplicate content.

## 4. PERFORMANCE MONITORING

### 4.1 Model Performance Analysis
- **Use Case ID**: FN_07
- **Use Case Name**: Analyze Model Performance
- **Description**: Evaluates the trained model's performance on test data.
- **Primary Actor**: Developer
- **Secondary Actor**: None
- **Precondition**: Model is trained and test dataset is available.
- **Postcondition**: Performance metrics and evaluation report are generated.

**Main Flow:**
1. Developer runs performance evaluation.
2. System loads the trained model.
3. System loads the test dataset.
4. System makes predictions on test data.
5. System calculates accuracy, precision, recall, and F1-score.
6. System generates confusion matrix.
7. System displays performance metrics.

**Alternative Flows:**
- Model not trained: System prompts to train model first.
- Test data missing: System shows error "Test dataset not found."
- Low performance: System suggests retraining with different parameters.

### 4.2 Confidence Score Analysis
- **Use Case ID**: FN_08
- **Use Case Name**: Analyze Confidence Scores
- **Description**: Analyzes the confidence scores of model predictions to understand reliability.
- **Primary Actor**: User/Developer
- **Secondary Actor**: None
- **Precondition**: Model has made predictions on test data.
- **Postcondition**: Confidence score distribution and analysis are displayed.

**Main Flow:**
1. System loads prediction results.
2. System calculates confidence score statistics.
3. System identifies high-confidence vs low-confidence predictions.
4. System generates confidence score distribution.
5. System displays confidence analysis report.

**Alternative Flows:**
- No predictions available: System prompts to run predictions first.
- Low confidence scores: System shows warning about model uncertainty.

## 5. USER INTERFACE

### 5.1 Dashboard View
- **Use Case ID**: FN_09
- **Use Case Name**: View Dashboard
- **Description**: Displays the main dashboard with analysis options and recent results.
- **Primary Actor**: User
- **Secondary Actor**: None
- **Precondition**: Web application is running and accessible.
- **Postcondition**: Dashboard is displayed with all available features.

**Main Flow:**
1. User opens the web application.
2. System loads the main dashboard.
3. System displays analysis options (Text/URL input).
4. System shows application title and description.
5. System displays usage instructions.
6. System shows model status and availability.

**Alternative Flows:**
- Model not loaded: System shows warning about model unavailability.
- Application error: System shows error page with troubleshooting info.

### 5.2 Result Display
- **Use Case ID**: FN_10
- **Use Case Name**: Display Results
- **Description**: Displays the classification results with appropriate styling and confidence visualization.
- **Primary Actor**: System
- **Secondary Actor**: User
- **Precondition**: Model has made a prediction on user input.
- **Postcondition**: Results are displayed with clear visual indicators.

**Main Flow:**
1. System receives prediction result.
2. System determines result type (Real/Fake).
3. System applies appropriate styling (green for real, red for fake).
4. System displays confidence score as percentage.
5. System shows confidence bar visualization.
6. System displays result in styled container.

**Alternative Flows:**
- Low confidence: System shows warning about uncertain prediction.
- Error in prediction: System shows error message with retry option.

## 6. SYSTEM ADMINISTRATION

### 6.1 Application Startup
- **Use Case ID**: FN_11
- **Use Case Name**: Start Application
- **Description**: Initializes and starts the fake news detector web application.
- **Primary Actor**: Developer/Administrator
- **Secondary Actor**: None
- **Precondition**: All dependencies are installed and model files are available.
- **Postcondition**: Web application is running and accessible.

**Main Flow:**
1. Administrator runs the Streamlit application.
2. System initializes the web framework.
3. System loads the trained model and tokenizer.
4. System sets up the user interface.
5. System starts the web server.
6. System displays the application URL.

**Alternative Flows:**
- Port already in use: System shows error and suggests different port.
- Model loading fails: System shows error and stops startup.
- Dependencies missing: System shows error about missing packages.

### 6.2 Error Handling
- **Use Case ID**: FN_12
- **Use Case Name**: Handle Errors
- **Description**: Manages and displays appropriate error messages for various failure scenarios.
- **Primary Actor**: System
- **Secondary Actor**: User
- **Precondition**: An error condition has occurred.
- **Postcondition**: User receives clear error message and guidance.

**Main Flow:**
1. System detects an error condition.
2. System identifies the type of error.
3. System generates appropriate error message.
4. System displays error message to user.
5. System provides troubleshooting guidance if applicable.

**Alternative Flows:**
- Critical error: System logs error and suggests restart.
- Network error: System suggests checking internet connection.
- Model error: System suggests retraining the model.

## 7. BATCH PROCESSING

### 7.1 Batch Analysis
- **Use Case ID**: FN_13
- **Use Case Name**: Batch Analysis
- **Description**: Allows users to analyze multiple news articles at once by uploading a CSV file.
- **Primary Actor**: User
- **Secondary Actor**: None
- **Precondition**: User has a CSV file with news articles to analyze.
- **Postcondition**: Batch analysis results are generated and downloadable.

**Main Flow:**
1. User selects "Batch Analysis" option.
2. User uploads CSV file with news articles.
3. System validates the file format and content.
4. System processes each article through the model.
5. System generates results for all articles.
6. System provides downloadable results file.

**Alternative Flows:**
- Invalid file format: System shows error "Please upload a valid CSV file."
- File too large: System shows error "File size exceeds limit."
- Processing error: System shows partial results with error report.

## 8. MODEL RETRAINING

### 8.1 Model Retraining
- **Use Case ID**: FN_14
- **Use Case Name**: Retrain Model
- **Description**: Allows developers to retrain the model with new data or different parameters.
- **Primary Actor**: Developer
- **Secondary Actor**: None
- **Precondition**: New training data or updated parameters are available.
- **Postcondition**: Updated model is trained and saved.

**Main Flow:**
1. Developer runs retraining script with new parameters.
2. System loads the new training data.
3. System initializes model with previous weights or fresh weights.
4. System trains the model with new data.
5. System evaluates performance on validation set.
6. System saves the updated model if performance improves.

**Alternative Flows:**
- Performance degradation: System warns about potential overfitting.
- Insufficient new data: System suggests using more training data.
- Training failure: System rolls back to previous model version.

---

## SUMMARY

This use case document covers all major functionalities of the Fake News Detector project:

1. **News Analysis** (FN_01-FN_02): Core functionality for analyzing text and URL inputs
2. **Model Management** (FN_03-FN_04): Training and loading the BERT model
3. **Dataset Management** (FN_05-FN_06): Preparing and validating the training dataset
4. **Performance Monitoring** (FN_07-FN_08): Evaluating model performance and confidence
5. **User Interface** (FN_09-FN_10): Dashboard and result display functionality
6. **System Administration** (FN_11-FN_12): Application startup and error handling
7. **Batch Processing** (FN_13): Analyzing multiple articles at once
8. **Model Retraining** (FN_14): Updating the model with new data

Each use case includes detailed main flows and alternative flows to handle various scenarios and edge cases that may occur during system operation.
