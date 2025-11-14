import torch
import torch.nn as nn
import length_optimization
from torch.utils.data import TensorDataset, DataLoader
import numpy as np



def get_predictions(model, inputs):
    model.eval() # Set model to evaluation mode 

    # Disable gradient computation/tracking to speed up inference
    with torch.no_grad():
        X = torch.tensor(np.array(inputs), dtype=torch.float32)
        predictions = model(X)

    return predictions


def evaluate_accuracy(labels, predictions):
    criterion = nn.MSELoss()

    labels = torch.tensor(np.array(labels), dtype=torch.float32).reshape(-1, 1)
    test_loss = criterion(labels, predictions)
   
    # Calculates mean absolute percentage error (mape)
    accuracy = 100 - torch.mean(torch.abs((predictions - labels) / labels)) * 100

    print(f'Average test loss: {test_loss:.2f}')
    print(f'Average accuracy: {accuracy:.2f}%\n')

def evaluate_accuracies_by_length(actual, predictions):
    preds = predictions.numpy().squeeze()
    labels = np.array(actual)
    accuracies = []

    max_length = np.max(labels)
    iterations = int(max_length // 10 + 1)
    print(f"Total bins: {iterations}, Max length: {max_length}")
    for i in range(iterations):
        filter = labels // 10 == i
        filtered_labels = labels[filter]
        filtered_preds = preds[filter]

        if len(filtered_labels) == 0:
           accuracies.append(np.nan)
           continue 

        accuracy = 100 - np.mean(abs((filtered_preds - filtered_labels) / filtered_labels)) * 100
        accuracies.append(accuracy)
    
    for i in range(len(accuracies)):
       print(f'Accuracy of coils size {i*10}-{i*10+10} = {accuracies[i]:.2f}%')

if __name__ == "__main__":
    # Load saved parameters into new model instance
    model = length_optimization.Model()
    print("Loading model...")
    checkpoint = torch.load("saved_model.pt")
    model.load_state_dict(checkpoint)

    print("Generating testing data...")
    inputs, labels = length_optimization.generate_data()

    print("Generating predictions...")
    predictions = get_predictions(model, inputs)

    print("Evaluating model accuracy...")
    evaluate_accuracy(labels, predictions)

    print("Evaluating model accuracy by length...")
    evaluate_accuracies_by_length(labels, predictions)