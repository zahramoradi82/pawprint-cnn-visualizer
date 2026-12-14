"""Train the app's classifier with the same data split as the baseline notebook."""

import argparse
import json

import numpy as np
import tensorflow as tf

from pet_model import MODEL_PATH, PIXELS, ROOT, decide, model_input, open_image, pet_support


def split_dataset(root):
    rng = np.random.default_rng(42)
    files, labels = [], []
    groups = [[], [], []]
    for label, name in enumerate(('cat', 'dog')):
        members = sorted(p for p in (root / name).iterdir()
                         if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
        if len(members) < 10:
            raise ValueError(f'Too few images in {root / name}')
        positions = rng.permutation(np.arange(len(files), len(files) + len(members)))
        bounds = [int(len(members) * .8), int(len(members) * .9)]
        for group, partition in zip(groups, np.split(positions, bounds)):
            group.extend(partition.tolist())
        files.extend(members)
        labels.extend([label] * len(members))
    return files, np.asarray(labels), [rng.permutation(group) for group in groups]


def extract(backbone, files):
    features, supports = [], []
    for start in range(0, len(files), 32):
        images = np.stack([model_input(open_image(path)) for path in files[start:start + 32]])
        batch = tf.keras.applications.mobilenet_v2.preprocess_input(images.astype(np.float32))
        embedding, scores = backbone(batch, training=False)
        features.append(np.asarray(embedding))
        supports.append(pet_support(np.asarray(scores)))
        if start % 640 == 0:
            print(f'Features: {start + len(images)}/{len(files)}', flush=True)
    return np.concatenate(features), np.concatenate(supports)


def evaluate(y, scores, supports):
    decisions = [decide(float(score), float(support)) for score, support in zip(scores, supports)]
    selected = np.array([{'cat': 0, 'dog': 1, 'unknown': -1}[item.category] for item in decisions])
    accepted = int(np.sum(selected != -1))
    correct = int(np.sum(selected == y))
    return {'images': len(y), 'head_correct': int(np.sum((scores >= .5) == y)),
            'accepted': accepted, 'correct': correct, 'unknown': len(y) - accepted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=lambda path: ROOT / path, required=True)
    parser.add_argument('--weights', default='imagenet')
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    files, labels, (train, validation, test) = split_dataset(args.data)
    net = tf.keras.applications.MobileNetV2(weights=args.weights)
    # Keep both the feature vector and the original ImageNet scores for the app.
    backbone = tf.keras.Model(net.input, [net.get_layer('global_average_pooling2d').output, net.output])
    backbone.trainable = False
    features, support = extract(backbone, files)

    head = tf.keras.Sequential([
        tf.keras.Input(shape=features.shape[1:]),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation='sigmoid', kernel_regularizer=tf.keras.regularizers.l2(.001)),
    ], name='cat_dog_head')
    head.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    head.fit(features[train], labels[train], validation_data=(features[validation], labels[validation]),
             batch_size=64, epochs=20, verbose=2,
             callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    inputs = tf.keras.Input((PIXELS, PIXELS, 3), dtype='uint8')
    prepared = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    embedding, imagenet = backbone(prepared, training=False)
    serving = tf.keras.Model(inputs, [head(embedding, training=False), imagenet])
    serving.save(MODEL_PATH)

    results = {}
    for name, split in [('validation', validation), ('test', test)]:
        scores = np.asarray(head(features[split], training=False)).ravel()
        results[name] = evaluate(labels[split], scores, support[split])
    (ROOT / 'desktop_results.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
