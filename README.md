<p align="center"><img src="assets/banner.svg" width="100%" alt="Traffic Sign Classifier: A multi-scale CNN that reads 43 kinds of German road signs"></p>

> *A learning project from 2018, kept for reference and no longer maintained. Newer work is on [the project map](https://sharathsrini.github.io/map/).*

A car has to read road signs the way a driver does. This network looks at a 32×32 photo of a German traffic sign and says which of 43 signs it is, reaching **97.7% accuracy on the test set** it never saw during training.

### How it works

```mermaid
flowchart LR
    I["32×32 sign image"] --> P["Grayscale +<br/>CLAHE contrast<br/>equalisation"]
    P --> A["Augment rare classes<br/>rotate · shift · brightness"]
    A --> C1["Conv 1"] --> C2["Conv 2"] --> C3["Conv 3"]
    C1 -. flatten .-> F["Concatenate<br/>multi-scale features"]
    C2 -. flatten .-> F
    C3 -. flatten .-> F
    F --> D["Fully connected<br/>+ dropout"] --> O(["43 classes"])
```

Two ideas carry most of the gain over a plain LeNet:

- **Multi-scale features.** The outputs of all three convolution layers are fed to the classifier, not just the last one, so it sees fine edges and whole shapes at once.
- **Fixing the data.** Many photos are too dark or washed out, so CLAHE evens the contrast; classes with few examples are topped up with rotated, shifted and re-lit copies.

### The data

<table>
<tr><td width="50%" align="center"><img src="readme-pics/output_11_0.png" width="100%" alt="Training images per class: some signs are 10× rarer"><br><sub>Training images per class: some signs are 10× rarer</sub></td><td width="50%" align="center"><img src="readme-pics/output_14_0.png" width="100%" alt="Samples of one class, showing the lighting range"><br><sub>Samples of one class, showing the lighting range</sub></td></tr>
</table>

### Signs from the web

To check it works outside the dataset, I ran it on 12 sign photos found online, in [`Downloaded_Signs/`](Downloaded_Signs):

<table>
<tr><td width="25%" align="center"><img src="Downloaded_Signs/30%20speed.png" width="100%" alt="30 km/h"><br><sub>30 km/h</sub></td><td width="25%" align="center"><img src="Downloaded_Signs/yield.png" width="100%" alt="Yield"><br><sub>Yield</sub></td><td width="25%" align="center"><img src="Downloaded_Signs/noentry.png" width="100%" alt="No entry"><br><sub>No entry</sub></td><td width="25%" align="center"><img src="Downloaded_Signs/road%20work.png" width="100%" alt="Road work"><br><sub>Road work</sub></td></tr>
</table>

### Run it

```bash
git clone https://github.com/sharathsrini/Traffic-Sign-Classifier.git
cd Traffic-Sign-Classifier
pip install tensorflow opencv-python numpy matplotlib scikit-learn jupyter
jupyter notebook Traffic_Sign_Classifier_Final.ipynb
```

Download the [German Traffic Sign dataset](https://benchmark.ini.rub.de/gtsrb_news.html) pickles into a `data/` folder first. Trained for 100 epochs, batch size 128.

Built during the Udacity Self-Driving Car Engineer Nanodegree.

### Credits

A project of Udacity's Self-Driving Car Engineer Nanodegree, which supplied the brief and the notebook's outline. The signs are the [German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/). Feeding all layers to the classifier follows Sermanet and LeCun, 2011.

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
