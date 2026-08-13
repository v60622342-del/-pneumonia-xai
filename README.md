# Explainable pneumonia detection in chest X-rays

Interactive artefact for the MSc project *Explainable AI for Pneumonia Detection in Chest
X-rays: Integrating Grad-CAM with Transfer Learning* (University of Roehampton,
CMP060L050S, student A00074407).

An EfficientNet-B0 fine-tuned from ImageNet initialisation on the Kaggle paediatric chest
radiograph collection, evaluated on a patient-grouped 70/15/15 split. The app reports a
temperature-calibrated probability (T = 1.54) against an operating threshold of 0.196 on
the calibrated scale, fitted by Youden's J on validation data before the test partition
was opened, together with a Grad-CAM map of the evidence behind the reported class.

Held-out test performance: accuracy 0.976 [0.966, 0.986], recall 0.977, specificity
0.975, AUC-ROC 0.997 across 842 images from patients unseen during training.

## Decision support only

This tool does not provide a diagnosis. Any clinical decision requires assessment by a
qualified clinician. The model was trained on paediatric radiographs (ages 1-5) from a
single centre; it has not been validated on adults, nor on images from other
institutions. The heatmap shows where the model attended and is not a marker of
pathology.

A geometric confound is documented in the accompanying report: native image dimensions in
the source archive separate the two classes at AUC 0.909 on their own, so part of the
measured performance may rest on acquisition geometry rather than pathology.

## Running locally

    pip install -r requirements.txt
    streamlit run streamlit_app.py
