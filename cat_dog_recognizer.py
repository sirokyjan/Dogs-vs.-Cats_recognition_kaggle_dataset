import os
import base64
import tensorflow as tf
import pandas as pd
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import keras_tuner as kt

def create_and_compile_model(trained_model_weigths):

    print('Data augmentation')

    rotation_factor = 0.2
    zoom_factor = 0.2 

    data_augmentation = tf.keras.Sequential([
        tf.keras.Input(shape=(150, 150, 3)),
        # Randomly rotate images by up to 10% of 360 degrees
        tf.keras.layers.RandomRotation(rotation_factor, fill_mode='nearest'),
        # Randomly zoom in or out by up to 10%
        tf.keras.layers.RandomZoom(zoom_factor, fill_mode='nearest'),
        # Randomly shift the image's width by up to 10%
        tf.keras.layers.RandomTranslation(height_factor=0.1, width_factor=0.1, fill_mode='nearest'),
        tf.keras.layers.RandomFlip('horizontal'),
    ])

    print('Data augmentation summary')

    data_augmentation.summary()

    model = tf.keras.models.Sequential()

    model.add(tf.keras.Input(shape=(150, 150, 3)))

    model.add(tf.keras.layers.Rescaling(1./255))

    model.add(data_augmentation)

    print('Pretrained model')

    pre_trained_model = tf.keras.applications.inception_v3.InceptionV3( input_shape = (150, 150, 3),
                                                                        include_top = False,
                                                                        weights = None)
    pre_trained_model.load_weights(trained_model_weigths)
    # Freeze the weights of the layers.
    for layer in pre_trained_model.layers:
        layer.trainable = False

    last_layer = pre_trained_model.get_layer('mixed7')
    print('pretrained model: last layer output shape: ', last_layer.output.shape)
    last_output = last_layer.output
    partial_pretrained_model = tf.keras.Model(pre_trained_model.input, last_output)
        
    model.add(partial_pretrained_model)

    l2_rate = 0.0005
    l2_reg = tf.keras.regularizers.l2(l2_rate)
    
    model.add(tf.keras.layers.Flatten())

    model.add(tf.keras.layers.Dense(
                units=1024,
                activation='relu',
                kernel_regularizer=l2_reg
            ))
    
    model.add(tf.keras.layers.Dropout(0.2))

    model.add(tf.keras.layers.Dense(1, activation=tf.nn.sigmoid))
     

    learning_rate = 0.0001
    optimizer_choice = 'rmsprop'
    
    if optimizer_choice == 'adam':
        optimizer =tf.keras.optimizers.Adam(learning_rate=learning_rate,
                                        #beta_1=0.9,
                                        #beta_2=0.999,
                                        #epsilon=1e-07,
                                        #amsgrad=False,
                                        #weight_decay=None,
                                        #clipnorm=None,
                                        #clipvalue=None,
                                        #global_clipnorm=None,
                                        #use_ema=False,
                                        #ema_momentum=0.99,
                                        #ema_overwrite_frequency=None,
                                        #loss_scale_factor=None,
                                        #gradient_accumulation_steps=None,
                                        name='adam',
                                        #**kwargs
                                    ) 
        
    if optimizer_choice == 'rmsprop':
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    
    

    # Compile the model
    model.compile(
        optimizer=optimizer,#'rmsprop',
        loss='binary_crossentropy',
        #loss_weights=None,
        metrics=['accuracy'],
        #weighted_metrics=None,
        #run_eagerly=False,
        #steps_per_execution=1,
        #jit_compile='auto',
        #auto_scale_loss=True
	)

    return model
    

def create_fit_dataset(path):

    train_dataset, validation_dataset = tf.keras.utils.image_dataset_from_directory(
        path,
        #labels='inferred',
        label_mode='binary',
        #class_names=None,
        color_mode='rgb',
        batch_size=64,
        image_size=(150, 150),
        #shuffle=True,
        seed=123, # Using a seed ensures the split is the same every time
        validation_split=0.2,
        subset='both',
        #interpolation='bilinear',
        #follow_links=False,
        #crop_to_aspect_ratio=True, TODO
        #pad_to_aspect_ratio=False,
        #data_format=None,
        #verbose=True
    )

    return train_dataset, validation_dataset

def create_test_dataset(path, image_size=(150, 150)):
    """
    Loads images from a directory for testing, assuming no labels are present.
    It applies rescaling to normalize pixel values.

    Args:
        path (str): The path to the directory containing the test images.
        batch_size (int): The number of images per batch.
        image_size (tuple): The target size for the images (height, width).

    Returns:
        A tf.data.Dataset object containing the scaled test images.
    """
    # --- 1. Load the data from the directory ---
    # Set labels=None because the test set has no labels.
    # We don't need validation_split or subset for the test set.
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        path,
        labels=None,  # This is the key change for test data
        color_mode='rgb',
        batch_size=64,
        image_size=image_size,
        shuffle=False  # It's good practice to not shuffle test data
    )
    
    print(f"Number of test batches: {test_dataset.cardinality().numpy()}")

    return test_dataset #rescalled by nn


def plot_training_charts(training_history, json_log_path, output_filename):
    """
    Saves the Keras training history to a JSON file and plots the loss and
    accuracy metrics for both training and validation sets as an interactive HTML chart.

    Args:
        training_history: A Keras History object returned by the model.fit() method.
        json_log_path (str): The file path to save the history log as a JSON file.
        output_filename (str): The file path to save the interactive HTML chart.
    """
    # The actual data is stored in the .history attribute, which is a dictionary.
    history_dict = training_history.history
    serializable_history = {key: [float(value) for value in values] for key, values in history_dict.items()}

    # --- 1. Save the history dictionary to a JSON file ---
    print(f"Saving training history log to {json_log_path}...")
    try:
        with open(json_log_path, 'w') as f:
            json.dump(serializable_history, f, indent=4)
        print("History log saved successfully.")
    except IOError as e:
        print(f"Error saving history log: {e}")


    # --- 2. Create the interactive plot ---
    print(f"\nVisualizing training history and saving to {output_filename}...")
    
    if not history_dict or 'loss' not in history_dict or 'accuracy' not in history_dict:
        print("Warning: History is missing 'loss' or 'accuracy' keys. Cannot plot chart.")
        return

    # Create a figure with two side-by-side subplots.
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Model Loss', 'Model Accuracy'))

    epochs = list(range(1, len(history_dict['loss']) + 1))

    # --- Plot Loss (Training vs. Validation) ---
    # The 'name' argument is what creates the entry in the legend.
    fig.add_trace(go.Scatter(x=epochs, y=history_dict['loss'], name='Training Loss', mode='lines+markers'), row=1, col=1)
    
    # This block explicitly checks for validation loss and plots it on the SAME chart.
    if 'val_loss' in history_dict:
        fig.add_trace(go.Scatter(x=epochs, y=history_dict['val_loss'], name='Validation Loss', mode='lines+markers'), row=1, col=1)

    # --- Plot Accuracy (Training vs. Validation) ---
    # The 'name' argument creates the legend entry for accuracy.
    fig.add_trace(go.Scatter(x=epochs, y=history_dict['accuracy'], name='Training Accuracy', mode='lines+markers'), row=1, col=2)
    
    # This block explicitly checks for validation accuracy and plots it on the SAME chart.
    if 'val_accuracy' in history_dict:
        fig.add_trace(go.Scatter(x=epochs, y=history_dict['val_accuracy'], name='Validation Accuracy', mode='lines+markers'), row=1, col=2)

    # --- Update layout, titles, and legend ---
    fig.update_layout(
        title_text="Model Training History",
        # The legend is configured here to be visible and placed above the charts.
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy", row=1, col=2)

    # --- 3. Save the figure to an HTML file ---
    try:
        fig.write_html(output_filename)
        print(f"Interactive chart saved successfully to {output_filename}")
    except IOError as e:
        print(f"Error saving chart: {e}")

def save_predictions_to_csv(predictions, output_path):
    """
    Saves the model's predictions to a CSV file in the Kaggle submission format.

    Args:
        predictions (np.ndarray): The output from the model.predict() method. 
                                  This is expected to be a 2D array where each
                                  row contains the probabilities for each class.
        output_path (str): The file path where the submission CSV will be saved.
    """
    # --- 1. Get the predicted label for each prediction ---
    # The model outputs probabilities for each of the 10 digits.
    # np.argmax finds the index of the highest probability for each row (axis=1).
    # This index corresponds to the predicted digit (0-9).
    predicted_labels = np.argmax(predictions, axis=1)

    # --- 2. Create the ImageId column ---
    # Kaggle submissions typically have an 'ImageId' that starts from 1.
    num_predictions = len(predicted_labels)
    image_ids = np.arange(1, num_predictions + 1)

    # --- 3. Create a pandas DataFrame ---
    # The DataFrame will have the required 'ImageId' and 'Label' columns.
    submission_df = pd.DataFrame({
        'ImageId': image_ids,
        'Label': predicted_labels
    })

    # --- 4. Save the DataFrame to a CSV file ---
    # index=False is crucial to prevent pandas from writing the DataFrame
    # index as an extra column in the file.
    try:
        submission_df.to_csv(output_path, index=False)
        print(f"Successfully saved {num_predictions} predictions to {output_path}")
    except IOError as e:
        print(f"Error saving file: {e}")

if __name__ == '__main__':

    try:
        current_dir = os.getcwd()
        print(f"Current path: {current_dir}")
        
        train_data_folder_path = os.path.join(current_dir, "training_data")
        test_data_folder_path = os.path.join(current_dir, "test_data")
        
        print(f"Decoded training dataset folder path: {train_data_folder_path}")
        print(f"Decoded test dataset folder path: {test_data_folder_path}")

        print()

        train_dataset, validation_dataset = create_fit_dataset(train_data_folder_path)
        for images, labels in train_dataset.take(1):
            print(f"Range for pixel values: {np.min(images[0]), np.max(images[0])}")

        num_train_elements = train_dataset.reduce(
                                tf.constant(0, dtype=tf.int64),
                                lambda count, element: count + tf.cast(tf.shape(element[0])[0], tf.int64)
                            )
        SHUFFLE_BUFFER_SIZE = int(num_train_elements.numpy())
        PREFETCH_BUFFER_SIZE = tf.data.AUTOTUNE
        train_dataset_final = train_dataset.cache().shuffle(SHUFFLE_BUFFER_SIZE).prefetch(PREFETCH_BUFFER_SIZE)
        validation_dataset_final = validation_dataset.cache().prefetch(PREFETCH_BUFFER_SIZE)

        print(f"Buffered {SHUFFLE_BUFFER_SIZE} images for the training dataset.")

        print()

        print(f"Create and compile model")
        trained_model_weigths = os.path.join(current_dir, "inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5")
        nn_model = create_and_compile_model(trained_model_weigths)

        """
        tuner = kt.Hyperband(
                create_and_compile_model,
                objective='val_accuracy',
                max_epochs=20, # Max epochs to train each model
                factor=3,
                directory='kt_dir', # Directory to store results
                project_name='mnist_tuning'
        )
        """

        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',    # Monitor the validation loss
            patience=15,            # Stop if val_loss doesn't improve for 5 epochs
            restore_best_weights=True # Restore model weights from the epoch with the best val_loss
        )

        learning_rate_scheduler = tf.keras.callbacks.ReduceLROnPlateau(   monitor='val_accuracy',
                                                factor=0.2,
                                                patience=7,
                                                #verbose=0,
                                                #mode='auto',
                                                #min_delta=0.0001,
                                                #cooldown=0,
                                                min_lr=0.00001,
                                                #**kwargs
                                            )
        """
        print("\nStarting hyperparameter search...")
        # --- Run the search ---
        tuner.search(
            train_dataset_final,
            epochs=50, # This is the overall number of epochs for the search process
            validation_data=validation_dataset_final,
            callbacks=[early_stopping_callback]
        )
        

        # --- Get the optimal hyperparameters ---
        best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]

        # --- Build the model with the optimal hyperparameters and train it ---
        print("\nTraining the best model...")
        
        nn_model = tuner.hypermodel.build(best_hps)
        """

        training_history = nn_model.fit(x=train_dataset_final,
                                        #y=None,
                                        #batch_size=None,
                                        epochs=100,
                                        #verbose='auto',
                                        callbacks=[early_stopping_callback, learning_rate_scheduler],
                                        #validation_split=0.0,
                                        validation_data=validation_dataset_final,
                                        #shuffle=True,
                                        #class_weight=None,
                                        #sample_weight=None,
                                        #initial_epoch=0,
                                        #steps_per_epoch=None,
                                        #validation_steps=None,
                                        #validation_batch_size=None,
                                        #validation_freq=1
                                        ) 
        
        print()

        history_log_path = os.path.join(current_dir, "training_history.json")
        loss_acc_chart_path = os.path.join(current_dir, "training_loss_acc_chart.html")
        plot_training_charts(training_history, history_log_path, loss_acc_chart_path)

        SAVED_MODEL_PATH = os.path.join(current_dir, "trained_model_complete.h5")
        nn_model.save(SAVED_MODEL_PATH)
        print("\nModel saved to {SAVED_MODEL_PATH}")

        test_dataset = create_test_dataset(test_data_folder_path)
        predictions = nn_model.predict(test_dataset, #x
                                       #batch_size=None, 
                                       verbose=False, 
                                       #steps=None, 
                                       #callbacks=None
                                       )

        prediction_csv_path = os.path.join(current_dir, "submission.csv")
        save_predictions_to_csv(predictions, prediction_csv_path)

    except ValueError as e:
        print(f"\nError: {e}")