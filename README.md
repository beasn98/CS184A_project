Project.ipynb contains the complete notebook with the models already trained off the data

ModelTraining.py contains the actual training code for the model as well as the creation of the confusion matrix figure.

FeatureImportance.py contains code to generate and save the feature importance of all models we created.

TorchMLPWrapper.py is just a holder for our Pytorch MLP since joblib has special interactions with module names when saving pytorch models.