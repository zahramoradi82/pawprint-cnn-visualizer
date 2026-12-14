"""Prepare photos, run the classifier, and expose its intermediate activations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'pets_mobilenet.keras'
PIXELS = 224
CAT_CLASSES = slice(281, 286)
DOG_CLASSES = slice(151, 269)
MIN_PET_SUPPORT = 0.22
MIN_SPECIES_SCORE = 0.65
FILLCOLOR = (25, 30, 43)
FEATURE_LAYERS = {'early': 'Conv1_relu', 'middle': 'block_3_project_BN', 'deep': 'out_relu'}


def open_image(path):
    with Image.open(path) as source:
        if source.width * source.height > 35_000_000:
            raise ValueError('اندازهٔ عکس بیشتر از ۳۵ مگاپیکسل است.')
        source.draft('RGB', (1600, 1600))
        image = ImageOps.exif_transpose(source)
        if 'A' in image.getbands() or 'transparency' in image.info:
            background = Image.new('RGBA', image.size, (127, 127, 127, 255))
            image = Image.alpha_composite(background, image.convert('RGBA'))
        image = image.convert('RGB')
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        return image


def model_input(image):
    return np.asarray(ImageOps.pad(image, (PIXELS, PIXELS), Image.Resampling.BILINEAR,
                                   color=(127, 127, 127)), dtype=np.uint8)


def adjust_image(image, angle, brightness, cover):
    edited = image.rotate(angle, resample=Image.Resampling.BILINEAR,
                          fillcolor=FILLCOLOR) if angle else image.copy()
    if brightness != 100:
        edited = ImageEnhance.Brightness(edited).enhance(brightness / 100)
    if cover:
        fraction = (cover / 100) ** 0.5
        width, height = round(edited.width * fraction), round(edited.height * fraction)
        x, y = (edited.width - width) // 2, (edited.height - height) // 2
        edited.paste(FILLCOLOR, (x, y, x + width, y + height))
    return edited


def pet_support(imagenet):
    return imagenet[..., CAT_CLASSES].sum(axis=-1) + imagenet[..., DOG_CLASSES].sum(axis=-1)


@dataclass(frozen=True)
class Prediction:
    category: str
    support: float
    dog_score: float


@dataclass(frozen=True)
class NetworkSnapshot:
    arrays: dict[str, np.ndarray]
    prediction: Prediction


def decide(dog_score, support):
    certainty = max(dog_score, 1 - dog_score)
    if support < MIN_PET_SUPPORT or certainty < MIN_SPECIES_SCORE:
        return Prediction('unknown', support, dog_score)
    return Prediction('dog' if dog_score >= 0.5 else 'cat', support, dog_score)


class PetClassifier:
    def __init__(self):
        import tensorflow as tf

        self.model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        self.inspector = None

    def predict(self, images):
        batch = np.stack([model_input(image) for image in images])
        dog, imagenet = self.model(batch, training=False)
        return [decide(float(score), float(support)) for score, support in
                zip(np.asarray(dog).ravel(), pet_support(np.asarray(imagenet)))]

    def inspect(self, image):
        if self.inspector is None:
            import tensorflow as tf

            # Read activations from the same model that makes the prediction.
            backbone = self.model.get_layer('functional')
            features = [backbone.get_layer(name).output for name in FEATURE_LAYERS.values()]
            self.inspector = tf.keras.Model(backbone.input, [*features, *backbone.outputs])

        pixels = model_input(image)
        prepared = self.model.get_layer('rescaling')(pixels[None, ...])
        *features, vector, imagenet = self.inspector(prepared, training=False)
        dog = self.model.get_layer('cat_dog_head')(vector, training=False)
        score = float(np.asarray(dog)[0, 0])
        support = float(pet_support(np.asarray(imagenet))[0])
        arrays = {key: np.asarray(value)[0] for key, value in zip(FEATURE_LAYERS, features)}
        arrays.update(input=pixels, pool=np.asarray(vector)[0])
        return NetworkSnapshot(arrays, decide(score, support))
