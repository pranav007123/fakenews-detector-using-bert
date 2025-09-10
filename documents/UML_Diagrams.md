# UML Diagrams for Fake News Detector Project

## 1. Class Diagram

```mermaid
classDiagram
    class FakeNewsDetector {
        -model: BertForSequenceClassification
        -tokenizer: BertTokenizer
        -label_encoder: dict
        +load_model()
        +predict_news(text: str)
        +get_confidence()
    }

    class NewsDataset {
        -texts: List[str]
        -labels: List[int]
        -tokenizer: BertTokenizer
        -max_len: int
        +__len__()
        +__getitem__(idx: int)
    }

    class DataPreprocessor {
        -train_file: str
        -test_file: str
        +prepare_data()
        +balance_dataset()
        +split_data()
    }

    class ModelTrainer {
        -model: BertForSequenceClassification
        -tokenizer: BertTokenizer
        -training_args: TrainingArguments
        +train_model()
        +evaluate_model()
        +save_model()
    }

    class StreamlitApp {
        -model: FakeNewsDetector
        +main()
        +load_model()
        +predict_news()
        +display_results()
    }

    class TestModel {
        -model_path: str
        +test_model()
        +load_model()
        +run_predictions()
    }

    FakeNewsDetector --> NewsDataset
    ModelTrainer --> NewsDataset
    ModelTrainer --> DataPreprocessor
    StreamlitApp --> FakeNewsDetector
    TestModel --> FakeNewsDetector
```

## 2. Use Case Diagram

```mermaid
graph TB
    subgraph "Actors"
        User[End User]
        Admin[System Administrator]
        Developer[Developer]
    end

    subgraph "Fake News Detector System"
        UC1[Analyze News Text]
        UC2[Train Model]
        UC3[Test Model Performance]
        UC4[Prepare Dataset]
        UC5[Deploy Application]
        UC6[View Results]
        UC7[Manage Model Files]
    end

    User --> UC1
    User --> UC6
    Admin --> UC2
    Admin --> UC4
    Admin --> UC7
    Developer --> UC3
    Developer --> UC5
    Developer --> UC7
```

## 3. Sequence Diagram - News Analysis Process

```mermaid
sequenceDiagram
    participant User
    participant StreamlitApp
    participant FakeNewsDetector
    participant BERTModel
    participant Tokenizer
    participant LabelEncoder

    User->>StreamlitApp: Enter news text
    StreamlitApp->>FakeNewsDetector: predict_news(text)
    FakeNewsDetector->>Tokenizer: tokenize(text)
    Tokenizer-->>FakeNewsDetector: encoded_input
    FakeNewsDetector->>BERTModel: forward(encoded_input)
    BERTModel-->>FakeNewsDetector: logits
    FakeNewsDetector->>FakeNewsDetector: softmax(logits)
    FakeNewsDetector->>LabelEncoder: inverse_transform(prediction)
    LabelEncoder-->>FakeNewsDetector: label
    FakeNewsDetector-->>StreamlitApp: prediction, confidence
    StreamlitApp-->>User: Display results
```

## 4. Activity Diagram - Model Training Process

```mermaid
flowchart TD
    A[Start Training] --> B[Load Dataset]
    B --> C[Prepare Data]
    C --> D[Balance Classes]
    D --> E[Split Train/Test]
    E --> F[Initialize BERT Model]
    F --> G[Create Tokenizer]
    G --> H[Create Datasets]
    H --> I[Set Training Arguments]
    I --> J[Initialize Trainer]
    J --> K[Train Model]
    K --> L{Training Complete?}
    L -->|No| K
    L -->|Yes| M[Evaluate Model]
    M --> N[Save Model]
    N --> O[Save Tokenizer]
    O --> P[Save Label Encoder]
    P --> Q[End Training]
```

## 5. Component Diagram

```mermaid
graph TB
    subgraph "Frontend Layer"
        Streamlit[Streamlit Web App]
    end

    subgraph "Application Layer"
        AppLogic[Application Logic]
        PredictionEngine[Prediction Engine]
    end

    subgraph "Model Layer"
        BERTModel[BERT Model]
        Tokenizer[Tokenizer]
        LabelEncoder[Label Encoder]
    end

    subgraph "Data Layer"
        TrainingData[Training Data]
        TestData[Test Data]
        ModelFiles[Model Files]
    end

    subgraph "Utility Layer"
        DataPrep[Data Preprocessing]
        ModelTrainer[Model Trainer]
        TestUtils[Testing Utilities]
    end

    Streamlit --> AppLogic
    AppLogic --> PredictionEngine
    PredictionEngine --> BERTModel
    PredictionEngine --> Tokenizer
    PredictionEngine --> LabelEncoder
    BERTModel --> ModelFiles
    Tokenizer --> ModelFiles
    LabelEncoder --> ModelFiles
    DataPrep --> TrainingData
    ModelTrainer --> TrainingData
    TestUtils --> TestData
```

## 6. Deployment Diagram

```mermaid
graph TB
    subgraph "Development Environment"
        DevMachine[Development Machine]
        DevData[Development Data]
        DevModel[Development Model]
    end

    subgraph "Production Environment"
        WebServer[Web Server]
        AppServer[Application Server]
        ModelServer[Model Server]
        Database[(Model Storage)]
    end

    subgraph "User Environment"
        UserBrowser[User Browser]
        MobileApp[Mobile App]
    end

    DevMachine --> DevData
    DevMachine --> DevModel
    WebServer --> AppServer
    AppServer --> ModelServer
    ModelServer --> Database
    UserBrowser --> WebServer
    MobileApp --> WebServer
```

## 7. State Diagram - Model Training States

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> DataPreparation: Start Training
    DataPreparation --> ModelInitialization: Data Ready
    ModelInitialization --> Training: Model Ready
    Training --> Evaluation: Training Complete
    Evaluation --> ModelSaving: Evaluation Complete
    ModelSaving --> Deployment: Model Saved
    Deployment --> Idle: Deployment Complete
    Training --> Training: Continue Training
    Evaluation --> Training: Retrain
```

## 8. Package Diagram

```mermaid
graph TB
    subgraph "Fake News Detector Project"
        subgraph "Core Package"
            App[app.py]
            ModelTrainer[model/train_final.py]
            DataPrep[prepare_dataset.py]
        end
        
        subgraph "Model Package"
            TrainFast[model/train_fast.py]
            TrainFixed[model/train_fixed.py]
            Retrain[model/retrain_fixed.py]
        end
        
        subgraph "Testing Package"
            TestModel[test_model.py]
            TestFixed[test_fixed_model.py]
            TestPath[test_path.py]
        end
        
        subgraph "Data Package"
            Dataset[data/dataset.csv]
            TrainData[data/train.csv]
            TestData[data/test.csv]
        end
        
        subgraph "Saved Models"
            SavedModel[saved_bert_model/]
            SavedModelFast[saved_bert_model_fast/]
            SavedModelFinal[saved_bert_model_final/]
        end
    end
```

## 9. Entity Relationship Diagram

```mermaid
erDiagram
    DATASET {
        string text
        string label
        string title
        string subject
        string date
    }
    
    MODEL {
        string model_path
        string tokenizer_path
        string label_encoder_path
        float accuracy
        float f1_score
        datetime created_date
    }
    
    PREDICTION {
        string input_text
        string predicted_label
        float confidence_score
        datetime prediction_time
    }
    
    TRAINING_LOG {
        int epoch
        float loss
        float accuracy
        datetime timestamp
    }
    
    DATASET ||--o{ MODEL : "used_for_training"
    MODEL ||--o{ PREDICTION : "makes"
    MODEL ||--o{ TRAINING_LOG : "generates"
```

## 10. System Architecture Diagram

```mermaid
graph TB
    subgraph "User Interface"
        UI[Web Interface<br/>Streamlit]
    end
    
    subgraph "Application Layer"
        API[Prediction API]
        Cache[Model Cache]
    end
    
    subgraph "Machine Learning Layer"
        BERT[BERT Model]
        NLP[NLP Pipeline]
        Metrics[Evaluation Metrics]
    end
    
    subgraph "Data Layer"
        RawData[Raw News Data]
        ProcessedData[Processed Data]
        ModelStorage[Model Storage]
    end
    
    subgraph "Infrastructure"
        WebServer[Web Server]
        FileSystem[File System]
        Logging[Logging System]
    end
    
    UI --> API
    API --> Cache
    Cache --> BERT
    BERT --> NLP
    NLP --> Metrics
    BERT --> ModelStorage
    RawData --> ProcessedData
    ProcessedData --> BERT
    API --> WebServer
    ModelStorage --> FileSystem
    Metrics --> Logging
```

---

## Key System Components:

1. **Frontend**: Streamlit web application for user interaction
2. **Backend**: Python-based prediction engine using BERT
3. **Data Processing**: Pandas and scikit-learn for data preparation
4. **Model Training**: Hugging Face Transformers for BERT fine-tuning
5. **Model Storage**: Saved models with tokenizers and label encoders
6. **Testing Framework**: Comprehensive testing utilities
7. **Deployment**: Web-based deployment with model caching

## System Features:

- **Real-time Prediction**: Instant fake news classification
- **Confidence Scoring**: Probability-based predictions
- **Model Persistence**: Saved models for quick loading
- **Data Balancing**: Balanced training datasets
- **Performance Metrics**: Accuracy, F1-score, precision, recall
- **User-friendly Interface**: Clean web interface
- **Scalable Architecture**: Modular design for easy extension 