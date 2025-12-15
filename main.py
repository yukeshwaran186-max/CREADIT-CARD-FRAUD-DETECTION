"""
Main pipeline for Credit Card Fraud Detection.
Orchestrates all steps: preprocessing, imbalance handling, training, and evaluation.
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocess import preprocess_pipeline
from src.imbalance import apply_combined_strategy
from src.train import train_all_models
from src.evaluate import evaluate_all_models, save_evaluation_results, generate_all_plots
from src.predict import predict_from_csv, save_predictions, format_predictions_for_display


def main(data_path: str = 'data/creditcard.csv',
         imbalance_strategy: str = 'smote_only',
         test_size: float = 0.2,
         random_state: int = 42):
    """
    Main pipeline orchestration.
    
    Args:
        data_path (str): Path to CSV dataset
        imbalance_strategy (str): Strategy for handling imbalance ('smote_only', 'undersample_only', 'combined')
        test_size (float): Test set proportion
        random_state (int): Random seed for reproducibility
    """
    
    print("\n" + "="*80)
    print("CREDIT CARD FRAUD DETECTION - MAIN PIPELINE")
    print("="*80 + "\n")
    
    # ==================== STEP 1: PREPROCESSING ====================
    print("\nSTEP 1: PREPROCESSING DATA")
    print("-" * 80)
    
    if not os.path.exists(data_path):
        print(f"\n[ERROR] Data file not found at {data_path}")
        print("Please download the creditcard.csv dataset and place it in the data/ directory")
        print("Dataset source: https://www.kaggle.com/mlg-ulb/creditcardfraud")
        return
    
    preprocessed_data = preprocess_pipeline(
        data_path=data_path,
        test_size=test_size,
        random_state=random_state,
        save_scaler=True,
        scaler_path='models/scaler.pkl'
    )
    
    X_train = preprocessed_data['X_train']
    X_test = preprocessed_data['X_test']
    y_train = preprocessed_data['y_train']
    y_test = preprocessed_data['y_test']
    
    # ==================== STEP 2: HANDLE IMBALANCE ====================
    print("\n\nSTEP 2: HANDLING CLASS IMBALANCE")
    print("-" * 80)
    
    X_train_balanced, y_train_balanced = apply_combined_strategy(
        X_train, y_train,
        strategy=imbalance_strategy,
        random_state=random_state
    )
    
    # ==================== STEP 3: TRAIN MODELS ====================
    print("\n\nSTEP 3: TRAINING MODELS")
    print("-" * 80)
    
    models = train_all_models(
        X_train_balanced, y_train_balanced,
        models_dir='models',
        random_state=random_state
    )
    
    # ==================== STEP 4: EVALUATE MODELS ====================
    print("\n\nSTEP 4: EVALUATING MODELS")
    print("-" * 80)
    
    evaluation_results = evaluate_all_models(models, X_test, y_test)
    
    # Save evaluation results
    save_evaluation_results(evaluation_results, output_dir='outputs')
    
    # Generate and save plots
    generate_all_plots(evaluation_results, X_test, y_test, output_dir='outputs')
    
    # ==================== STEP 5: MAKE PREDICTIONS ====================
    print("\n\nSTEP 5: MAKING PREDICTIONS")
    print("-" * 80)
    
    print("\nGenerating example predictions on test set...")
    
    # Use the best model (e.g., Random Forest) for final predictions
    best_model = models['Random Forest']
    
    # Prepare test data as DataFrame for prediction
    import pandas as pd
    test_df = pd.DataFrame(X_test, columns=preprocessed_data['feature_names'])
    
    from src.predict import predict_batch
    prediction_results = predict_batch(
        best_model,
        preprocessed_data['scaler'],
        test_df,
        model_name='Random Forest'
    )
    
    # Save predictions
    save_predictions(prediction_results, output_path='outputs/predictions.json')
    
    # Display predictions
    print(format_predictions_for_display(prediction_results, max_transactions=5))
    
    # ==================== SUMMARY ====================
    print("\n\nPIPELINE SUMMARY")
    print("="*80)
    
    print("\nModels Trained:")
    for model_name in models.keys():
        print(f"  ✓ {model_name}")
    
    print("\nEvaluation Metrics Computed:")
    print("  ✓ Precision")
    print("  ✓ Recall")
    print("  ✓ F1-Score")
    print("  ✓ ROC-AUC")
    print("  ✓ Confusion Matrix")
    print("  ✓ Classification Report")
    
    print("\nOutputs Generated:")
    print("  ✓ Trained models in /models")
    print("  ✓ Evaluation metrics in /outputs/evaluation_results.json")
    print("  ✓ Confusion matrices in /outputs")
    print("  ✓ ROC curves in /outputs")
    print("  ✓ Predictions in /outputs/predictions.json")
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80 + "\n")
    
    # Print top model performance
    print("\nBest Model Performance on Test Set:")
    print("-" * 80)
    best_f1 = 0
    best_model_name = None
    for model_name, results in evaluation_results.items():
        f1 = results['metrics']['f1']
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = model_name
    
    if best_model_name:
        best_results = evaluation_results[best_model_name]
        print(f"\nBest Model: {best_model_name}")
        print(f"  F1-Score: {best_results['metrics']['f1']:.4f}")
        print(f"  Precision: {best_results['metrics']['precision']:.4f}")
        print(f"  Recall: {best_results['metrics']['recall']:.4f}")
        if 'roc_auc' in best_results['metrics']:
            print(f"  ROC-AUC: {best_results['metrics']['roc_auc']:.4f}")
    
    print("\n")


if __name__ == '__main__':
    # Run the main pipeline
    main(
        data_path='data/creditcard.csv',
        imbalance_strategy='smote_only',
        test_size=0.2,
        random_state=42
    )
