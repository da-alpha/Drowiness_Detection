import tensorflow as tf
from tensorflow.keras import layers, models, applications
import config


def create_hybrid_model(
    input_shape=(224, 224, 3),
    learning_rate=None,
    dropout_rate=None,
    dense_units=None,
):
    """
    MobileNetV2 + EAR hybrid model.

    Parameters
    ----------
    learning_rate : float, optional
        Overrides config.LEARNING_RATE when provided by grid search.
    dropout_rate  : float, optional
        Dropout applied after the image-feature Dense layer and the
        combined Dense layer.  Defaults to 0.5 / 0.3 when not given.
    dense_units   : int, optional
        Width of the final combined Dense layer.  Defaults to 64.
    """
    lr           = learning_rate if learning_rate is not None else config.LEARNING_RATE
    drop         = dropout_rate  if dropout_rate  is not None else 0.5
    drop_combined = max(0.1, drop - 0.2)      # slightly lower for the merged branch
    units        = dense_units   if dense_units   is not None else 64

    # ── Image branch (MobileNetV2 backbone) ──────────────────────────────────
    base_model = applications.MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False

    image_input = layers.Input(shape=input_shape, name='eye_image')
    x = base_model(image_input, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    image_features = layers.Dense(128, activation='relu', name='image_features')(x)
    image_features = layers.Dropout(drop)(image_features)

    # ── EAR branch ────────────────────────────────────────────────────────────
    ear_input    = layers.Input(shape=(2,), name='ear_values')
    ear_features = layers.Dense(16, activation='relu')(ear_input)
    ear_features = layers.Dense(32, activation='relu')(ear_features)

    # ── Fusion head ───────────────────────────────────────────────────────────
    combined = layers.Concatenate()([image_features, ear_features])
    x = layers.Dense(units, activation='relu')(combined)
    x = layers.Dropout(drop_combined)(x)
    output = layers.Dense(1, activation='sigmoid', name='eye_state')(x)

    model = models.Model(
        inputs=[image_input, ear_input],
        outputs=output
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
    )
    return model


def create_simple_cnn_model(input_shape=(224, 224, 3)):
    """Lightweight baseline CNN (no EAR input)."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid'),
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )
    return model