import tensorflow as tf
from tensorflow import keras
import keras_tuner as kt
import matplotlib.pyplot as plt
import numpy as np

# ── 1. Load CIFAR-10 Dataset (Modified from original Fashion MNIST) ───────────
print("Loading CIFAR-10 dataset...")
(img_train, label_train), (img_test, label_test) = keras.datasets.cifar10.load_data()

# Normalize pixel values
img_train = img_train.astype('float32') / 255.0
img_test  = img_test.astype('float32') / 255.0

# Flatten labels
label_train = label_train.flatten()
label_test  = label_test.flatten()

class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

print(f'Train shape: {img_train.shape}')
print(f'Test shape:  {img_test.shape}')

# ── 2. Baseline Model ─────────────────────────────────────────────────────────
print("\nBuilding baseline model...")
b_model = keras.Sequential([
    keras.layers.Flatten(input_shape=(32, 32, 3)),
    keras.layers.Dense(units=512, activation='relu', name='baseline_dense_1'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(128, activation='relu', name='baseline_dense_2'),
    keras.layers.Dense(10, activation='softmax')
])

b_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

b_model.summary()

NUM_EPOCHS = 5
print("\nTraining baseline model...")
b_history = b_model.fit(
    img_train, label_train,
    epochs=NUM_EPOCHS,
    validation_split=0.2,
    verbose=1
)

b_eval = b_model.evaluate(img_test, label_test, return_dict=True)
print(f"\nBaseline - Loss: {b_eval['loss']:.4f} | Accuracy: {b_eval['accuracy']:.4f}")

# ── 3. Hypermodel Builder (Modified: added dropout tuning + extra dense layer) ─
def model_builder(hp):
    model = keras.Sequential()
    model.add(keras.layers.Flatten(input_shape=(32, 32, 3)))

    # Tune units in first Dense layer (32 to 512)
    hp_units_1 = hp.Int('units_1', min_value=32, max_value=512, step=32)
    model.add(keras.layers.Dense(units=hp_units_1, activation='relu', name='tuned_dense_1'))

    # Tune dropout rate (new: not in original)
    hp_dropout = hp.Float('dropout', min_value=0.1, max_value=0.5, step=0.1)
    model.add(keras.layers.Dropout(rate=hp_dropout))

    # Tune units in second Dense layer (new: not in original)
    hp_units_2 = hp.Int('units_2', min_value=32, max_value=256, step=32)
    model.add(keras.layers.Dense(units=hp_units_2, activation='relu', name='tuned_dense_2'))

    model.add(keras.layers.Dense(10, activation='softmax'))

    # Tune learning rate
    hp_lr = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=hp_lr),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    return model

# ── 4. Instantiate Tuner (Modified: using RandomSearch instead of Hyperband) ──
print("\nSetting up RandomSearch tuner...")
tuner = kt.RandomSearch(
    model_builder,
    objective='val_accuracy',
    max_trials=5,
    directory='kt_dir',
    project_name='cifar10_randomsearch',
    overwrite=True
)

tuner.search_space_summary()

# ── 5. Early Stopping Callback ────────────────────────────────────────────────
stop_early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)

# ── 6. Run Hyperparameter Search ──────────────────────────────────────────────
print("\nStarting hyperparameter search...")
tuner.search(
    img_train, label_train,
    epochs=NUM_EPOCHS,
    validation_split=0.2,
    callbacks=[stop_early],
    verbose=1
)

# ── 7. Get Best Hyperparameters ───────────────────────────────────────────────
best_hps = tuner.get_best_hyperparameters()[0]
print(f"""
Best hyperparameters found:
  units_1:       {best_hps.get('units_1')}
  units_2:       {best_hps.get('units_2')}
  dropout:       {best_hps.get('dropout')}
  learning_rate: {best_hps.get('learning_rate')}
""")

# ── 8. Train Best Model ───────────────────────────────────────────────────────
print("Training best model with optimal hyperparameters...")
h_model = tuner.hypermodel.build(best_hps)
h_model.summary()

h_history = h_model.fit(
    img_train, label_train,
    epochs=NUM_EPOCHS,
    validation_split=0.2,
    verbose=1
)

h_eval = h_model.evaluate(img_test, label_test, return_dict=True)
print(f"\nHypertuned - Loss: {h_eval['loss']:.4f} | Accuracy: {h_eval['accuracy']:.4f}")

# ── 9. Compare Results ────────────────────────────────────────────────────────
print("\n" + "="*50)
print("RESULTS COMPARISON")
print("="*50)
print(f"Baseline  - Loss: {b_eval['loss']:.4f} | Accuracy: {b_eval['accuracy']:.4f}")
print(f"Hypertuned - Loss: {h_eval['loss']:.4f} | Accuracy: {h_eval['accuracy']:.4f}")
print(f"Improvement: {(h_eval['accuracy'] - b_eval['accuracy'])*100:.2f}%")

# ── 10. Plot Training History ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(b_history.history['accuracy'], label='Baseline Train', color='blue')
axes[0].plot(b_history.history['val_accuracy'], label='Baseline Val', color='blue', linestyle='--')
axes[0].plot(h_history.history['accuracy'], label='Hypertuned Train', color='orange')
axes[0].plot(h_history.history['val_accuracy'], label='Hypertuned Val', color='orange', linestyle='--')
axes[0].set_title('Accuracy: Baseline vs Hypertuned')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(b_history.history['loss'], label='Baseline Train', color='blue')
axes[1].plot(b_history.history['val_loss'], label='Baseline Val', color='blue', linestyle='--')
axes[1].plot(h_history.history['loss'], label='Hypertuned Train', color='orange')
axes[1].plot(h_history.history['val_loss'], label='Hypertuned Val', color='orange', linestyle='--')
axes[1].set_title('Loss: Baseline vs Hypertuned')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('training_comparison.png', dpi=150)
plt.show()
print("Plot saved as training_comparison.png ✓")

# ── 11. Save Best Model ───────────────────────────────────────────────────────
h_model.save('best_model.keras')
print("Best model saved as best_model.keras ✓")
print("\nDone!")