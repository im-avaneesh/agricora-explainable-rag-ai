# Agricora AI

Agricora AI predicts crop diseases from a leaf photo, shows which parts of the photo influenced the
prediction, and writes advice that links every statement to a page in a small library of farming guides.
If the model is not confident, it says so and gives no advice.

![Diagnosis of tomato early blight](docs/images/result.jpg)

> This is a student project, not a professional diagnosis. Confirm results with a local agricultural
> extension officer before treating a crop.

## Results

The model was tested once on 5,789 images. No exact copy of them, and no photo grouped as the same leaf, was
used for training.

| Test images | Count | Accuracy | 95% interval | Macro F1 |
|---|---|---|---|---|
| **All 44 classes** | 5,789 | **95.2%** | 94.5–95.9% | **0.927** |
| Cassava (field photos) | 386 | 72.8% | 68.2–77.1% | 0.734 |
| Rice | 361 | 69.8% | 64.7–74.8% | 0.679 |
| The other 11 crops | 5,042 | 98.8% | 98.3–99.2% | 0.983 |

**The 95.2% needs care.** Most of the images show a single leaf on a plain background, which is easy. Cassava, photographed
in the field, is a better guide to real use. Expect lower accuracy on a farm.

When the model answers "uncertain" below 56% confidence, it still answers 96.2% of the test images and is
right on 97.1% of those. For rice it answers only 65.9%.

<details>
<summary>Confusion matrix</summary>

![Confusion matrix](reports/test/confusion_matrix.png)

Most mistakes are between healthy and diseased rice, and between healthy and diseased cassava.
</details>

Scores for every class are in [reports/test/metrics.json](reports/test/metrics.json).

## The data leak, and how it was fixed

An earlier version of this project reported 92.5% accuracy. That number was wrong.

- **The problem:** 5,064 of its 5,741 test images were exact copies of training or validation images. On the
  677 images the model had never seen, all of them cassava, it scored only 52.9%.
- **The fix:** 14,189 duplicate files were removed. Similar photos were then grouped, using image embeddings, perceptual
  hashes and camera file numbers, and each group was placed in a single split.
- **The guard:** [tests/test_splits.py](tests/test_splits.py) fails if any image or group appears in two splits.

The model was then retrained on the clean splits, with one change at a time. The run was chosen on validation data:

| Run | Validation accuracy | Validation macro F1 |
|---|---|---|
| Original training recipe | 93.4% | 0.900 |
| + data augmentation | 92.2% | 0.889 |
| + 12 fine-tuning epochs instead of 3 | 94.1% | 0.913 |
| **+ 100 unfrozen layers instead of 20** | **94.8%** | **0.919** |

Each run used one random seed, so small differences may be chance.

## How it works

```mermaid
flowchart TD
    A[Leaf photo] --> B[EfficientNetB0 classifier]
    B --> C{Confidence at least 56%?}
    C -- No --> D[Uncertain: retake the photo, no advice]
    C -- Yes --> E[Prediction and Grad-CAM heatmap]
    E --> F[Vector and BM25 search, for this crop only]
    F --> G[Keep passages that name the disease]
    G --> H[Re-rank with a cross-encoder]
    H --> I[Gemini writes statements with source numbers]
    I --> J[Code checks every statement]
    J --> K[Advice with links to its sources]
```

**Checks on the written advice.** A statement is removed if:

- it has no valid source number
- it gives a dose, rate or time interval without the exact words of the source
- it is not similar to the passage it cites

If the language model fails, the app says so and shows the source passages. It never shows made-up advice.

**Retrieval.** Measured on 62 questions with a known answer page:

| Method | Recall@5 | MRR | Median time |
|---|---|---|---|
| BM25 keyword search | 0.61 | 0.68 | 6 ms |
| Vector search | 0.65 | 0.82 | 6 ms |
| Both combined | 0.71 | 0.83 | 14 ms |
| **Both combined, then re-ranked** | **0.77** | **0.90** | 425 ms |

Re-ranking helps most. After it, the choice of search method makes no clear difference. These questions
were drafted with AI help and are not yet checked by a person, so treat the scores as provisional.

Without the rule that a passage must name the disease, 42 of 198 retrieved passages did not mention it. For example, a
search for tomato early blight returned late blight pages.

The reasons behind each choice, and what each one costs, are in [docs/DECISIONS.md](docs/DECISIONS.md).

## Screenshots

| Home | Upload |
|---|---|
| ![Home page](docs/images/home.jpg) | ![Upload page](docs/images/diagnose.jpg) |
| **Not confident: no advice** | **No source in the library: no advice** |
| ![Uncertain result](docs/images/uncertain.jpg) | ![Disease without sources](docs/images/no_source.jpg) |
| **History** | **Dashboard** |
| ![History page](docs/images/history.jpg) | ![Dashboard](docs/images/dashboard.jpg) |

The app also has a [light theme](docs/images/light_theme.jpg).

## Run it

You need Python 3.9, 3.10 or 3.11. The trained model (17 MB) is included.

```bash
git clone https://github.com/im-avaneesh/agricora-explainable-rag-ai.git
cd agricora-explainable-rag-ai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and fill in:

- `SECRET_KEY`, which is required. The file shows the command that creates one.
- `GEMINI_API_KEY`, which is optional. Without it the app still predicts, but writes no advice.

Then start the app and open http://127.0.0.1:5001.

```bash
python app.py
```

### Get the model

`models/v2/` holds the trained model, its class names and its confidence settings. To train it yourself, see
[Reproduce the results](#reproduce-the-results).

### Add the knowledge library

A new clone has no library, so it shows predictions without advice. The guides belong to their publishers and
are not included. [data/knowledge/manifest.csv](data/knowledge/manifest.csv) lists each one with its title, publisher and checksum. Put the files in
`data/knowledge_library/` under the paths in the `file` column, then run:

```bash
pip install -r requirements-dev.txt
python -m scripts.build_index
```

The build stops if a file is missing or differs from the manifest. The download address of many files was not recorded,
so finding the same edition may take some searching.

### Docker

```bash
docker build -t agricora .
docker run --env-file .env -p 127.0.0.1:5001:5001 \
  -v "$PWD/data/knowledge_index_v2:/app/data/knowledge_index_v2" agricora
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests cover the splits, confidence settings, advice checks, web pages, bad uploads and service failures. They need no
API key, because the language model is replaced by a stub. GitHub Actions runs them on every pull request.

## Reproduce the results

Place the images in `image data/<split>/<crop>/<disease>/`. Then:

```bash
python -m ml.build_splits
python -m ml.train baseline      # then augment, longer, unfreeze
python -m ml.finalize            # choose the run and the confidence threshold, on validation data
python -m ml.evaluate            # the test set, once
python -m scripts.evaluate_retrieval
```

These scripts refuse to overwrite an existing model or test result. The four training runs took from 17 minutes to
over an hour each on an Apple M5 laptop.

## Project structure

```
app.py, config.py     Flask app and settings
routes/, templates/   Web pages
services/vision/      Prediction, Grad-CAM heatmap, photo checks
services/advice/      Search, language model, advice checks
ml/                   Splits, training, calibration, evaluation
scripts/              Build the search index, evaluate retrieval
data/splits/v1/       Which image belongs to which split
data/knowledge/       List of source documents
reports/              Results written by the scripts
tests/                Automated tests
docs/DECISIONS.md     Why things are built this way
```

**Built with** TensorFlow and Keras, Flask, ChromaDB, Sentence Transformers, Gemini, SQLite, OpenCV and Bootstrap.

## Limitations

- It knows 44 classes across 13 crops. A photo of anything else may still get a confident wrong answer.
- It has not been tested on field photos from an independent source. That is the next step.
- Some classes have few test images. Healthy potato has 16.
- The library has nothing on grape esca or grape leaf blight, so those get no advice.
- The advice checks can miss an error, such as a missing "not". Always read the source.
- Pesticide rules differ by country and change over time. Some guides in the library are old.
- The heatmap shows roughly what influenced the model. It is not a map of the infection.

## Data

The images come from the public PlantVillage dataset, plus cassava and rice leaf sets.

- **Pepper, potato and tomato:** [Plant Village Dataset](https://www.kaggle.com/datasets/adilmubashirchaudhry/plant-village-dataset)
  on Kaggle, a modified subset of PlantVillage shared by Adil Mubashir Chaudhry. Its page gives the licence as CC BY-NC-SA 4.0,
  which does not allow commercial use. By file name, it contains all of this project's pepper and potato photos and
  88% of its tomato photos.
- **The other crops, and the remaining tomato photos:** the download links were not recorded.

Images and documents belong to their owners and are not covered by this repository.
