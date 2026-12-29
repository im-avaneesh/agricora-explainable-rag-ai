# Decisions

Each entry gives the problem, the options, the choice and its cost. "Measured" means a script in this
repository produces the number. "Read" means it was seen in the code but not tested.

## 1. Test images leaked into training

**Problem (measured).** The original split had 5,741 test images, and 5,064 of them were exact copies of
training or validation images. The old model scored 92.5% overall: 97.8% on the copied images, but 52.9%
on the 677 images it had never seen, all of them cassava. The old accuracy figure is not valid.

**Options.** (a) Delete exact copies only. (b) Also keep near-identical photos in one split.

**Choice: (b).** PlantVillage photographs the same leaf several times, so removing exact copies is not
enough. [`ml/build_splits.py`](../ml/build_splits.py) groups images, then gives each whole group to one split. Two images are linked if:

- their ImageNet embeddings have a cosine similarity of at least 0.95, or
- their perceptual hashes differ by at most 2 bits under any flip or 90° turn, or
- they come from the same camera series, a few shots apart, and look similar.

**Why three rules.** Perceptual hashing alone mostly linked different leaves on the same plain background.
Embeddings alone missed some photos of one leaf that scored only 0.85. Camera file numbers catch those.

**Cost.** 14,189 of 53,303 files were removed as copies. Some small classes now have few test images
(16 for healthy potato), so their scores are uncertain. Grouping is a heuristic and can miss some pairs.

## 2. Confidence intervals resample leaf groups, not images

**Problem.** Ten photos of one leaf are not ten independent tests. Healthy grape has 26 test images from one group.

**Choice.** The bootstrap in [`ml/evaluate.py`](../ml/evaluate.py) draws whole groups. **Cost.** Wider, more honest intervals.

## 3. One change per training run

**Choice.** `baseline`, then `augment`, `longer` and `unfreeze` each add one change to the run before.
The run is chosen by macro F1 on the validation split, because accuracy hides weak small classes.
The test split is used once, after every choice is final.

**Result (measured).** `unfreeze` won with a validation macro F1 of 0.919, against 0.900 for the baseline. Augmentation
alone made it slightly worse. On the test split it scored 95.2% accuracy and 0.927 macro F1, but only 72.8% on
cassava field photos and 69.8% on rice.

The interval for macro F1 was corrected once after the test run, because it counted classes missing from a resample as
zero. The model, threshold and scores did not change.

**Cost.** Each setting was trained once with one seed, so small differences between runs may be chance.

## 4. The app may answer "uncertain"

**Problem.** The old app always named a disease and gave treatment advice, even for a photo of a cat.

**Choice.** Temperature scaling makes the confidence match the real accuracy. Below a threshold chosen on
validation data, the app asks for a new photo and shows no advice.

**Result (measured).** Temperature 1.34, threshold 56%. On the test split the app answers 96.2% of images and is right on
97.1% of those. The images it calls uncertain would have been right only 47% of the time.

**Cost.** Some correct predictions are withheld. The threshold also does not reliably detect plants or objects
outside the 44 classes, because it was tuned only on known classes.

## 5. Sources with invented text were removed

**Problem (measured).** Five indexed documents contained self-written text credited to real organisations
such as ICAR and FAO. They were cited in 30 of 149 saved recommendations. Other files had the wrong
publisher in their file name.

**Choice.** [`data/knowledge/manifest.csv`](../data/knowledge/manifest.csv) records what each PDF says it is, with a checksum. Only 62 of 92 files
are indexed. The build stops if a file is missing or changed. The PDFs are not in the repository, because
they belong to their publishers.

**Cost.** Fewer sources. Two grape diseases have none, so the app says so instead of giving advice.

## 6. Chunks of 150 words instead of 400

**Problem.** The embedding model reads at most 256 tokens, so the end of each old chunk was never searchable.

**Choice.** 150 words with 30 words of overlap. **Cost.** About 11,000 chunks, more than before. The two sizes
were not compared on the question set, so the reason is the token limit and not a measured gain.

## 7. Evidence must name the disease

**Problem (measured).** A search for tomato early blight mostly returned *late* blight pages, which need different
treatment. A score cutoff does not fix this: one question with no answer in the library scored 0.87, while an
answerable one scored 0.37.

Without the rule below, 42 of 198 passages did not name the disease.

**Choice.** A passage is used only if it contains the disease's name or its pathogen
(`names_disease` in [`services/labels.py`](../services/labels.py)). **Cost.** Useful passages that do not repeat the name are lost, and the patterns
need upkeep.

## 8. Hybrid search with re-ranking

**Choice.** Vector and BM25 results are merged, then re-ordered by a cross-encoder. The numbers are in
[`reports/retrieval.json`](../reports/retrieval.json). Re-ranking is what helps. With it, vector, BM25 and hybrid search are equal
within the error margin, so hybrid was kept as a safe default and not because it won.

**Cost.** Re-ranking is the slowest step of retrieval. The questions were drafted from pages found partly by
keyword search, which may favour BM25, and they still need checking by a person.

## 9. Code checks each statement the language model writes

**Problem (read).** The old app cited every source for every section, and showed made-up "mock" advice when the
language model failed. **Measured:** 16 of 52 cached results were failures saved as if they were answers.

**Choice.** [`services/advice/checks.py`](../services/advice/checks.py) removes a statement if it has no valid source number, if it gives an amount without
the exact words of the source, or if it is not similar to the passage it cites. Failures are shown as failures
and never cached.

**Cost.** Some true statements are removed. The similarity check compares meaning loosely, so it can miss a
wrong statement, such as one with "not" removed.

## 10. Git history was not rewritten

**Problem.** Old commits still contain the PDFs, so a clone stays large (about 300 MB on GitHub).

**Choice.** Removed from the current version only. Rewriting history changes every commit ID and cannot
be undone for people who already cloned the repository, so it needs the owner's explicit decision.

## Next: a test set of real field photos

Most of the data was photographed on plain backgrounds, so the test score does not show how the model does on
a farm. The planned next step is to test on photos from another source, such as the public PlantDoc dataset,
after checking its licence and size, and removing any image that is already in the training data. No training on it.
