# Pawprint

Pawprint is a small cat-and-dog classifier built for a computer graphics course. Open a photo, rotate it, change its brightness, or cover the center, then watch how the model's scores change. The **Neural network** tab lets you inspect the feature maps that MobileNetV2 produced for that same image.

![Pawprint demo showing a photo being edited and a MobileNetV2 feature map](docs/demo.gif)

## Run it locally

Use Python 3.11 and run these commands from the project directory in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe web_ui.py
```

The app opens on `localhost`. You can also double-click `Start-Cats-Dogs.cmd` after setup. The included `pets_mobilenet.keras` checkpoint runs on a CPU. Once the dependencies are installed, you can run the demo offline with the two included sample photos or a photo from your device.

Use **English / فارسی** at the top to switch languages. The browser remembers your choice.

## What happens to the image

JavaScript and Canvas draw the original and edited photos side by side. The preview updates as you drag a slider, then the app asks the model for another prediction after a short pause. Flask passes the prepared image to TensorFlow. The neural network view reads intermediate values from that same model and scales the colors to the range of the selected channel.

## Test results

The coursework dataset contained 3,000 cat and dog images. I used 2,400 for training the classifier, 300 for validation, and 300 for testing. The MobileNetV2 backbone used ImageNet weights and stayed frozen during training.

| Model on the same 300 test photos | Correct | Incorrect | Uncertain |
| --- | ---: | ---: | ---: |
| Baseline CNN | 219 | 81 | 0 |
| Pawprint with its uncertainty check | 280 | 2 | 18 |

The app returned a correct label for **280 of 300 photos (93.3%)**. In a separate check on 26 sample images of other subjects, it marked 25 uncertain and classified one horse silhouette as a dog. The split-by-split counts are in [desktop_results.json](desktop_results.json).

## Train on your own images

Place your images under `data/cat/` and `data/dog/`, then run the training script.

```powershell
.\.venv\Scripts\python.exe train_desktop.py --data data
```

Training uses the supplied photos and downloads the pretrained ImageNet weights if they are missing from the Keras cache. The script writes a new checkpoint and evaluation report. To experiment with the earlier CNN, install `requirements-notebook.txt` and open [the baseline notebook](Cats_and_Dogs_Interactive.ipynb) in JupyterLab. Set `PAWPRINT_DATASET` if your images are outside `data/`.

## Credits

- The cat sample is Chelsea, photographed by Stefan van der Walt and released under CC0. [scikit-image sample documentation](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)
- The dog sample is *Portrait of a labrador retriever* by Dktue, released under CC0. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Portrait_of_a_labrador_retriever.jpg)
- The Persian interface uses Vazirmatn. [Bundled SIL Open Font License](assets/fonts/OFL.txt)
- The model starts with Keras's pretrained ImageNet weights for MobileNetV2. [Keras documentation](https://keras.io/api/applications/mobilenet/mobilenet_models/)
