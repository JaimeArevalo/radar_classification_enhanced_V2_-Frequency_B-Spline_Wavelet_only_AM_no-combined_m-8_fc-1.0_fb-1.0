import os
import time
import numpy as np
import logging
from tqdm import tqdm  
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, 
    classification_report,
    accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns

# Try to import the TensorFlow model, but fall back to the alternative
try:
    from src.model import RadarSignalClassifier
    USE_TENSORFLOW = True
except ImportError:
    from src.model_alternative import SimpleRadarSignalClassifier as RadarSignalClassifier
    USE_TENSORFLOW = False

class ModelTrainer:
    def __init__(self, data_loader):
        """
        Initialize ModelTrainer
        
        Args:
            data_loader (DataLoader): Data loader object with train/test data
        """
        # Set up logger
        self.logger = logging.getLogger('src.train')
        
        # Store data loader
        self.data_loader = data_loader
        
        # Set up results directories
        self.results_dir = 'results'
        self._create_directories()
    
    def _create_directories(self):
        """Create results directories if they don't exist"""
        os.makedirs(os.path.join(self.results_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'plots'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'logs'), exist_ok=True)
    
    def _calculate_class_weights(self, y):
        """
        Calculate class weights based on class distribution and confusion patterns
        
        Args:
            y (numpy.ndarray): Class labels (encoded)
            
        Returns:
            dict: Class weights
        """
        # Get class names
        class_names = self.data_loader.get_class_names()
        
        # Get class distribution
        unique_classes, class_counts = np.unique(y, return_counts=True)
        total_samples = len(y)
        
        # Calculate base weights (inverse of class frequency)
        base_weights = total_samples / (len(unique_classes) * class_counts)
        
        # Create weight dictionary using class indices
        class_weights = {i: base_weights[i] for i in range(len(unique_classes))}
        
        # Adjust weights for similar signal types
        # Increase weights for classes that are more likely to be confused
        for i, class_name_i in enumerate(class_names):
            for j, class_name_j in enumerate(class_names):
                if i != j:
                    # Check if classes are similar (e.g., different AM types)
                    if ('AM' in class_name_i and 'AM' in class_name_j) or \
                       ('PULSED' in class_name_i and 'PULSED' in class_name_j):
                        # Increase weights for both classes
                        class_weights[i] *= 1.2
                        class_weights[j] *= 1.2
        
        # Normalize weights
        max_weight = max(class_weights.values())
        class_weights = {k: v/max_weight for k, v in class_weights.items()}
        
        self.logger.info(f"Calculated class weights: {dict(zip(class_names, class_weights.values()))}")
        return class_weights
    
    def train_model(self, epochs=50, batch_size=64, use_class_weights=True, use_early_stopping=True):
        """
        Train a model on the data
        
        Args:
            epochs (int): Number of training epochs
            batch_size (int): Training batch size
            use_class_weights (bool): Whether to use class weights
            use_early_stopping (bool): Whether to use early stopping
        
        Returns:
            dict: Training results
        """
        # Start timing
        start_time = time.time()
        
        # Get data from data loader
        X_train, X_val, X_test, y_train, y_val, y_test = (
            self.data_loader.X_train,
            self.data_loader.X_val,
            self.data_loader.X_test,
            self.data_loader.y_train_encoded,
            self.data_loader.y_val_encoded,
            self.data_loader.y_test_encoded
        )
        
        # Check if data is loaded
        if X_train is None or y_train is None:
            self.logger.warning("Data not loaded. Loading data now.")
            X_train, X_val, X_test, y_train, y_val, y_test = self.data_loader.load_data()
        
        # Log data shapes
        self.logger.info(f"Training data: {X_train.shape}, {y_train.shape}")
        self.logger.info(f"Validation data: {X_val.shape}, {y_val.shape}")
        self.logger.info(f"Testing data: {X_test.shape}, {y_test.shape}")
        
        # Calculate class weights if requested
        class_weights = None
        if use_class_weights:
            class_weights = self._calculate_class_weights(y_train)
        
        # Create and train model
        self.logger.info("Creating model...")
        
        # Create model with input shape from training data
        classifier = RadarSignalClassifier(
            input_shape=X_train.shape[1:],
            num_classes=len(np.unique(y_train))
        )
        
        # Train model
        self.logger.info(f"Training model for {epochs} epochs with batch size {batch_size}")
        history = classifier.train(
            X_train, y_train,
            X_val, y_val,  # Using validation data during training
            epochs=epochs,
            batch_size=batch_size,
            class_weights=class_weights,
            use_early_stopping=use_early_stopping,
            verbose=1
        )
        
        # Evaluate model on test data
        self.logger.info("Evaluating model on test data")
        test_loss, test_accuracy = classifier.evaluate(X_test, y_test)
        self.logger.info(f"Test accuracy: {test_accuracy:.4f}")
        
        # Get predictions
        y_proba = classifier.predict(X_test)
        y_pred = np.argmax(y_proba, axis=1)
        
        # Get detailed metrics
        report = classification_report(
            y_test, 
            y_pred, 
            target_names=self.data_loader.get_class_names(),
            output_dict=True
        )
        
        # Compute confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Save model
        classifier.save_model(os.path.join(self.results_dir, 'models', 'final_model.h5'))
        
        # Visualize results
        self._plot_training_history(history)
        self._plot_confusion_matrix(cm, self.data_loader.get_class_names())
        
        # Get total execution time
        execution_time = time.time() - start_time
        
        # Return results
        results = {
            'accuracy': test_accuracy,
            'loss': test_loss,
            'confusion_matrix': cm,
            'classification_report': report,
            'history': history,
            'execution_time': execution_time,
            'model_path': os.path.join(self.results_dir, 'models', 'final_model.h5'),
            'class_names': self.data_loader.get_class_names()
        }
        
        self.logger.info(f"Training completed in {execution_time:.2f} seconds")
        
        return results
    
    def train_with_cross_validation(self, epochs=50, batch_size=64, cv_splits=5,
                                  use_class_weights=True, use_early_stopping=True):
        """
        Train with cross-validation
        
        Args:
            epochs (int): Number of training epochs
            batch_size (int): Training batch size
            cv_splits (int): Number of cross-validation splits
            use_class_weights (bool): Whether to use class weights
            use_early_stopping (bool): Whether to use early stopping
        
        Returns:
            dict: Cross-validation results
        """
        # Start timing
        start_time = time.time()
        
        # Get data from data loader
        X, y = self.data_loader.X_train, self.data_loader.y_train_encoded
        
        if X is None or y is None:
            self.logger.warning("Data not loaded. Loading data now.")
            self.data_loader.load_data()
            X, y = self.data_loader.X_train, self.data_loader.y_train_encoded
        
        self.logger.info(f"Starting {cv_splits}-fold cross-validation")
        self.logger.info(f"Data shape: {X.shape}, Labels shape: {y.shape}")
        
        # Prepare cross-validation
        skf = StratifiedKFold(
            n_splits=cv_splits, 
            shuffle=True, 
            random_state=42
        )
        
        # Results storage
        cv_results = {
            'accuracies': [],
            'losses': [],
            'reports': [],
            'confusion_matrices': [],
            'histories': []
        }
        
        # Progress bar for cross-validation
        cv_progress = tqdm(
            enumerate(skf.split(X, y)), 
            total=cv_splits,
            desc="Cross-Validation Progress"
        )
        
        # Cross-validation loop
        for fold, (train_index, val_index) in cv_progress:
            self.logger.info(f"\nFold {fold+1}/{cv_splits}")
            
            # Split data
            X_train_fold, X_val_fold = X[train_index], X[val_index]
            y_train_fold, y_val_fold = y[train_index], y[val_index]
            
            self.logger.info(f"Training samples: {len(X_train_fold)}, Validation samples: {len(X_val_fold)}")
            
            # Create model
            model = RadarSignalClassifier(
                input_shape=X.shape[1:],
                num_classes=len(np.unique(y))
            )
            
            # Train model
            history = model.train(
                X_train_fold, y_train_fold,
                X_val_fold, y_val_fold,
                epochs=epochs,
                batch_size=batch_size,
                use_class_weights=use_class_weights,
                use_early_stopping=use_early_stopping,
                verbose=1
            )
            
            # Evaluate model
            val_loss, val_accuracy = model.evaluate(X_val_fold, y_val_fold)
            self.logger.info(f"Fold {fold+1} - Validation accuracy: {val_accuracy:.4f}")
            
            # Get predictions
            y_proba = model.predict(X_val_fold)
            y_pred = np.argmax(y_proba, axis=1)
            
            # Generate classification report
            report = classification_report(
                y_val_fold, 
                y_pred, 
                target_names=self.data_loader.get_class_names(),
                output_dict=True
            )
            
            # Compute confusion matrix
            cm = confusion_matrix(y_val_fold, y_pred)
            
            # Store results
            cv_results['accuracies'].append(val_accuracy)
            cv_results['losses'].append(val_loss)
            cv_results['reports'].append(report)
            cv_results['confusion_matrices'].append(cm)
            
            # Handle different history formats (TensorFlow vs. sklearn)
            if USE_TENSORFLOW:
                cv_results['histories'].append(history.history)
            else:
                cv_results['histories'].append(history)
        
        # Calculate overall metrics
        mean_accuracy = np.mean(cv_results['accuracies'])
        std_accuracy = np.std(cv_results['accuracies'])
        
        # Combine confusion matrices
        combined_cm = np.sum(cv_results['confusion_matrices'], axis=0)
        
        # Calculate mean F1 scores per class from reports
        class_names = self.data_loader.get_class_names()
        f1_scores = {cls: [] for cls in class_names}
        
        for report in cv_results['reports']:
            for cls in class_names:
                if cls in report:
                    f1_scores[cls].append(report[cls]['f1-score'])
        
        mean_f1_scores = {cls: np.mean(scores) for cls, scores in f1_scores.items()}
        
        # Train final model on all training data
        self.logger.info("\nTraining final model on all training data")
        final_results = self.train_model(
            epochs=epochs, 
            batch_size=batch_size,
            use_class_weights=use_class_weights,
            use_early_stopping=use_early_stopping
        )
        
        # Calculate total execution time
        execution_time = time.time() - start_time
        
        # Combine results
        results = {
            'cv_accuracies': cv_results['accuracies'],
            'mean_accuracy': mean_accuracy,
            'std_accuracy': std_accuracy,
            'mean_f1_scores': mean_f1_scores,
            'combined_confusion_matrix': combined_cm,
            'cv_reports': cv_results['reports'],
            'final_model_results': final_results,
            'execution_time': execution_time
        }
        
        self.logger.info(f"Cross-validation completed in {execution_time:.2f} seconds")
        self.logger.info(f"Mean accuracy: {mean_accuracy:.4f} ± {std_accuracy:.4f}")
        
        return results
    
    def _plot_training_history(self, history):
        """
        Plot training history
        
        Args:
            history (keras.callbacks.History): Training history object
        """
        plt.figure(figsize=(12, 4))
        
        # Plot accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training')
        plt.plot(history.history['val_accuracy'], label='Validation')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training')
        plt.plot(history.history['val_loss'], label='Validation')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'plots', 'training_history.png'))
        plt.close()
    
    def _plot_confusion_matrix(self, cm, class_names):
        """
        Plot confusion matrix
        
        Args:
            cm (numpy.ndarray): Confusion matrix
            class_names (list): List of class names
        """
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'plots', 'confusion_matrix.png'))
        plt.close()