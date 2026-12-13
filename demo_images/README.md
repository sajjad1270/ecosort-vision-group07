# EcoSort Vision sample gallery

These nine examples come from Group 07's original RealWaste test split. We chose one correctly predicted example per class to demonstrate the app. This selection does not provide a new accuracy estimate. The published held-out result is 606 correct out of 713 (84.99%).

Each click sends the selected JPEG through the same MobileNetV2 preprocessing and prediction function as an uploaded photo. The dataset label is used only for comparison. The model receives the image. The confidence scores come from the model at runtime.

## Image credits

Sam Single, Saeid Iranmanesh and Raad Raad (2023). [RealWaste](https://doi.org/10.24432/C5SS4G), UCI Machine Learning Repository. [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The original JPEGs are renamed with unchanged image data. The app resizes their previews for display. See [sources.csv](sources.csv) for the original filenames, labels, split and SHA-256 hashes. To replace an example, keep its filename, supply an image with the matching reference label and update these credits and the corresponding source record.
